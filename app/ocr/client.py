from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import re
import logging
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as ExecutorTimeoutError
from typing import ClassVar, Protocol
from urllib.parse import quote, urljoin

import httpx

from app.core.config import settings
from app.core.http import ExternalResponseTooLarge, request_with_response_limit


class OCRServiceUnavailable(Exception):
    """The configured OCR service could not be reached or is unavailable."""


class OCRInvalidResponse(Exception):
    """The OCR service returned a response outside its documented contract."""


class OCRUnreadableText(Exception):
    """The OCR service completed but did not find readable text."""


class OCRNoPlateDetected(OCRUnreadableText):
    """The OCR service completed but detected no vehicle number plate."""


class OCRInferenceFailed(Exception):
    """The remote OCR application reported an inference failure."""


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OCRRecognition:
    text: str
    confidence: float | None = None
    provider: str | None = None


class OCRClient(Protocol):
    provider_name: str

    def recognize(self, content: bytes, filename: str, content_type: str) -> OCRRecognition: ...


class HybridOCRClient:
    """Attempt local PaddleOCR once, then the Gradio Space for supported OCR failures."""

    provider_name = "hybrid"
    _fallback_errors = (
        OCRServiceUnavailable,
        OCRInferenceFailed,
        OCRInvalidResponse,
        OCRUnreadableText,
    )

    def __init__(self, primary: OCRClient, fallback: OCRClient):
        self.primary = primary
        self.fallback = fallback
        self.last_attempted_provider = primary.provider_name

    def recognize(self, content: bytes, filename: str, content_type: str) -> OCRRecognition:
        self.last_attempted_provider = self.primary.provider_name
        try:
            result = self.primary.recognize(content, filename, content_type)
            return OCRRecognition(result.text, result.confidence, self.primary.provider_name)
        except self._fallback_errors as primary_error:
            logger.warning(
                "OCR primary provider failed (provider=%s, exception_class=%s).",
                self.primary.provider_name,
                type(primary_error).__name__,
            )
            self.last_attempted_provider = self.fallback.provider_name
            logger.info("OCR fallback attempt (provider=%s).", self.fallback.provider_name)
            try:
                result = self.fallback.recognize(content, filename, content_type)
                return OCRRecognition(result.text, result.confidence, self.fallback.provider_name)
            except self._fallback_errors as fallback_error:
                logger.warning(
                    "OCR fallback provider failed (provider=%s, exception_class=%s).",
                    self.fallback.provider_name,
                    type(fallback_error).__name__,
                )
                raise fallback_error from primary_error


@dataclass
class _PaddleModelEntry:
    model: object
    inference_lock: threading.Lock


class PaddleOCRLocalClient:
    """Local CPU PaddleOCR adapter using only explicitly configured model files."""

    provider_name = "paddleocr_local"
    _model_cache: ClassVar[dict[tuple[str, str], _PaddleModelEntry]] = {}
    _model_cache_lock: ClassVar[threading.Lock] = threading.Lock()
    _model_files = ("inference.yml", "inference.pdiparams")
    _alternative_model_files = ("inference.json", "inference.pdmodel")

    def __init__(self, detection_model_dir: Path | str, recognition_model_dir: Path | str):
        self.detection_model_dir = Path(detection_model_dir).expanduser().resolve()
        self.recognition_model_dir = Path(recognition_model_dir).expanduser().resolve()

    @classmethod
    def model_dir_status(cls, model_dir: Path | str) -> dict[str, bool]:
        directory = Path(model_dir).expanduser()
        status = {
            "directory_exists": directory.is_dir(),
            **{filename: (directory / filename).is_file() for filename in cls._model_files},
            "inference_config_exists": any(
                (directory / filename).is_file() for filename in cls._alternative_model_files
            ),
        }
        status["ready"] = all(status.values())
        return status

    @classmethod
    def log_model_asset_status(
        cls,
        detection_model_dir: Path | str,
        recognition_model_dir: Path | str,
    ) -> None:
        for model_name, model_dir in (
            ("PP-OCRv5_mobile_det", Path(detection_model_dir).expanduser().resolve()),
            ("en_PP-OCRv5_mobile_rec", Path(recognition_model_dir).expanduser().resolve()),
        ):
            status = cls.model_dir_status(model_dir)
            # PaddleX loads the inference program from ``inference.pdmodel``.
            # The program file is reported separately from the config/weights
            # because a directory can pass the basic readiness check while
            # still being unloadable when the program file is absent.
            has_program_file = (model_dir / "inference.pdmodel").is_file()
            logger.info(
                "PaddleOCR model asset status (model=%s, directory=%s, directory_exists=%s, "
                "inference_yml=%s, inference_pdiparams=%s, inference_json_or_pdmodel=%s, ready=%s, "
                "inference_pdmodel=%s).",
                model_name,
                model_dir,
                status["directory_exists"],
                status["inference.yml"],
                status["inference.pdiparams"],
                status["inference_config_exists"],
                status["ready"],
                has_program_file,
            )

    def recognize(self, content: bytes, filename: str, content_type: str) -> OCRRecognition:
        if content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise OCRInvalidResponse("Local PaddleOCR received an unsupported image type")
        entry = self._get_model_entry()
        suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[content_type]
        temp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as image_file:
                image_file.write(content)
                temp_path = image_file.name
            with entry.inference_lock:
                results = entry.model.predict(temp_path)
        except Exception as exc:
            raise OCRInferenceFailed(
                f"Local PaddleOCR inference failed ({type(exc).__name__})."
            ) from None
        finally:
            if temp_path is not None:
                Path(temp_path).unlink(missing_ok=True)

        recognized: list[tuple[str, float | None]] = []
        try:
            for result in results:
                payload = result.json if hasattr(result, "json") else result
                if isinstance(payload, dict) and isinstance(payload.get("res"), dict):
                    payload = payload["res"]
                if not isinstance(payload, dict):
                    raise OCRInvalidResponse("Local PaddleOCR returned an invalid result")
                texts = payload.get("rec_texts") or []
                scores = payload.get("rec_scores") or []
                if not isinstance(texts, (list, tuple)):
                    raise OCRInvalidResponse("Local PaddleOCR returned invalid recognized text")
                for index, text in enumerate(texts):
                    if not isinstance(text, str) or not text.strip():
                        continue
                    score = scores[index] if isinstance(scores, (list, tuple)) and index < len(scores) else None
                    try:
                        confidence = float(score) if score is not None else None
                    except (TypeError, ValueError):
                        confidence = None
                    if confidence is not None and (not math.isfinite(confidence) or not 0 <= confidence <= 1):
                        confidence = None
                    recognized.append((text.strip(), confidence))
        except OCRInvalidResponse:
            raise
        except Exception:
            raise OCRInvalidResponse("Local PaddleOCR returned an invalid result") from None

        text = " ".join(value for value, _ in recognized).strip()
        if not text:
            raise OCRUnreadableText("Local PaddleOCR found no readable text")
        # The existing API has one scalar confidence field. Preserve a score
        # only when the model returned exactly one recognized text segment.
        confidence = recognized[0][1] if len(recognized) == 1 else None
        return OCRRecognition(text=text, confidence=confidence)

    def _get_model_entry(self) -> _PaddleModelEntry:
        key = (str(self.detection_model_dir), str(self.recognition_model_dir))
        with self._model_cache_lock:
            cached = self._model_cache.get(key)
            if cached is not None:
                return cached
            self._validate_model_dir(self.detection_model_dir)
            self._validate_model_dir(self.recognition_model_dir)
            try:
                model = self._create_model()
            except Exception as exc:
                # Surface the configured model-directory state so operators can
                # identify a missing/incomplete asset (e.g. a missing
                # inference.pdmodel program file) without leaking the upstream
                # exception message.
                self.log_model_asset_status(
                    self.detection_model_dir, self.recognition_model_dir
                )
                logger.error(
                    "Local PaddleOCR model initialization failed (exception_class=%s).",
                    type(exc).__name__,
                )
                # Preserve the original exception as the cause so the root
                # failure is retained for diagnostics instead of being discarded.
                raise OCRServiceUnavailable(
                    f"Local PaddleOCR model initialization failed ({type(exc).__name__})."
                ) from exc
            entry = _PaddleModelEntry(model=model, inference_lock=threading.Lock())
            self._model_cache[key] = entry
            return entry

    @classmethod
    def _validate_model_dir(cls, model_dir: Path) -> None:
        status = cls.model_dir_status(model_dir)
        if not status["directory_exists"] or not status["inference.yml"] or not status["inference.pdiparams"]:
            raise OCRServiceUnavailable(
                "Local PaddleOCR model files are missing. Configure "
                "OCR_PADDLE_DETECTION_MODEL_DIR and OCR_PADDLE_RECOGNITION_MODEL_DIR."
            )
        if not status["inference_config_exists"]:
            raise OCRServiceUnavailable(
                "Local PaddleOCR model files are incomplete. Configure valid local inference model directories."
            )

    def _create_model(self):
        # Explicit model directories below prevent PaddleX from resolving or
        # downloading models. Disable host checks and Hugging Face networking as
        # a second guard. Redirect only Paddle's caches to git-ignored storage.
        cache_root = Path(__file__).resolve().parents[2] / ".local-storage" / "paddleocr-smoke-bos"
        process_env = {
            "USERPROFILE": str(cache_root / "home"),
            "HOME": str(cache_root / "home"),
            "PADDLE_PDX_CACHE_HOME": str(cache_root / "paddlex"),
            "PADDLE_PDX_MODEL_SOURCE": "bos",
            "PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK": "True",
            "HF_HUB_OFFLINE": "1",
        }
        previous_env = {name: os.environ.get(name) for name in process_env}
        os.environ.update(process_env)
        try:
            from paddle import set_device
            from paddleocr import PaddleOCR

            set_device("cpu")
            return PaddleOCR(
                text_detection_model_name="PP-OCRv5_mobile_det",
                text_detection_model_dir=str(self.detection_model_dir),
                text_recognition_model_name="en_PP-OCRv5_mobile_rec",
                text_recognition_model_dir=str(self.recognition_model_dir),
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                enable_mkldnn=False,
                device="cpu",
            )
        finally:
            for name, old_value in previous_env.items():
                if old_value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = old_value


class BaiduUnlimitedOCRClient:
    """HTTP adapter for the extracted Unlimited-OCR FastAPI service."""

    provider_name = "baidu_unlimited_ocr"

    def __init__(self, service_url: str, timeout_seconds: float = 120.0, transport: httpx.BaseTransport | None = None):
        self.endpoint = urljoin(service_url.rstrip("/") + "/", "ocr")
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    def recognize(self, content: bytes, filename: str, content_type: str) -> OCRRecognition:
        try:
            with httpx.Client(timeout=self.timeout_seconds, transport=self.transport) as client:
                response = request_with_response_limit(
                    client,
                    "POST",
                    self.endpoint,
                    max_bytes=settings.max_external_response_bytes,
                    files={"file": (filename, content, content_type)},
                )
        except ExternalResponseTooLarge:
            raise OCRInvalidResponse("OCR service response exceeded the allowed size.") from None
        except httpx.TimeoutException as exc:
            raise OCRServiceUnavailable("OCR service timed out") from exc
        except httpx.RequestError as exc:
            raise OCRServiceUnavailable("OCR service request failed") from exc

        if response.status_code == 429 or response.status_code >= 500:
            raise OCRServiceUnavailable("OCR service is unavailable")
        if not response.is_success:
            raise OCRInvalidResponse("OCR service rejected the request")

        try:
            payload = response.json()
        except ValueError as exc:
            raise OCRInvalidResponse("OCR service returned invalid JSON") from exc

        if not isinstance(payload, dict) or payload.get("success") is not True:
            raise OCRInvalidResponse("OCR service returned an invalid response")

        text = payload.get("result")
        if not isinstance(text, str):
            raise OCRInvalidResponse("OCR service response has no text result")
        text = text.strip()
        if not text or text.casefold() == "no output found":
            raise OCRUnreadableText("OCR service found no readable text")

        # The extracted service's response contains success, filename, and
        # result only. It does not provide a confidence score.
        return OCRRecognition(text=text)


class HuggingFaceGradioOCRClient:
    """HTTP adapter for the public Baidu Gradio Space's queued OCR API."""

    provider_name = "huggingface_gradio"
    PROMPT = ""

    def __init__(
        self,
        space_url: str,
        mode: str = "gundam",
        transport: httpx.BaseTransport | None = None,
        connect_timeout_seconds: float = 10.0,
        read_timeout_seconds: float = 180.0,
    ):
        if mode not in {"gundam", "base"}:
            raise ValueError("OCR mode must be 'gundam' or 'base'")
        self.base_url = space_url.rstrip("/") + "/"
        self.mode = mode
        self.transport = transport
        self.timeout = httpx.Timeout(
            connect=connect_timeout_seconds,
            read=read_timeout_seconds,
            write=30.0,
            pool=10.0,
        )

    def recognize(self, content: bytes, filename: str, content_type: str) -> OCRRecognition:
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                upload_response = request_with_response_limit(
                    client,
                    "POST",
                    urljoin(self.base_url, "gradio_api/upload"),
                    max_bytes=settings.max_external_response_bytes,
                    files={"files": (filename, content, content_type)},
                )
                self._check_http_response(upload_response, "upload")
                uploaded = self._parse_json(upload_response, "upload")
                if (
                    not isinstance(uploaded, list)
                    or len(uploaded) != 1
                    or not isinstance(uploaded[0], str)
                    or not uploaded[0].strip()
                ):
                    raise OCRInvalidResponse("Hugging Face Space returned an invalid upload path")

                start_response = request_with_response_limit(
                    client,
                    "POST",
                    urljoin(self.base_url, "gradio_api/call/v2/run_ocr"),
                    max_bytes=settings.max_external_response_bytes,
                    json={
                        "image_path": {
                            "path": uploaded[0],
                            "meta": {"_type": "gradio.FileData"},
                        },
                        "mode": self.mode,
                        "prompt": self.PROMPT,
                    },
                )
                self._check_http_response(start_response, "OCR request")
                start_payload = self._parse_json(start_response, "OCR request")
                event_id = start_payload.get("event_id") if isinstance(start_payload, dict) else None
                if not isinstance(event_id, str) or not event_id.strip():
                    raise OCRInvalidResponse("Hugging Face Space response has no event ID")

                result_response = request_with_response_limit(
                    client,
                    "GET",
                    urljoin(self.base_url, f"gradio_api/call/run_ocr/{quote(event_id, safe='')}"),
                    max_bytes=settings.max_external_response_bytes,
                )
                self._check_http_response(result_response, "OCR result")
                text = self._parse_result_sse(result_response.text)
        except ExternalResponseTooLarge:
            raise OCRInvalidResponse("Hugging Face OCR Space response exceeded the allowed size") from None
        except httpx.TimeoutException as exc:
            raise OCRServiceUnavailable("Hugging Face OCR Space request timed out") from exc
        except httpx.RequestError as exc:
            raise OCRServiceUnavailable("Hugging Face OCR Space request failed") from exc

        if self._is_unreadable_text(text):
            raise OCRUnreadableText("Hugging Face OCR Space found no readable text")
        return OCRRecognition(text=text)

    @staticmethod
    def _is_unreadable_text(text: str) -> bool:
        normalized = text.strip().casefold()
        return not normalized or any(
            marker in normalized
            for marker in (
                "[no text detected]",
                "no readable text was found in the image",
            )
        )

    @staticmethod
    def _check_http_response(response: httpx.Response, operation: str) -> None:
        if response.is_success:
            return
        if response.status_code == 429 or response.status_code >= 500:
            raise OCRServiceUnavailable(f"Hugging Face Space {operation} is unavailable")
        raise OCRInvalidResponse(f"Hugging Face Space rejected the {operation}")

    @staticmethod
    def _parse_json(response: httpx.Response, description: str):
        try:
            return response.json()
        except ValueError as exc:
            raise OCRInvalidResponse(f"Hugging Face Space returned invalid {description} JSON") from exc

    @classmethod
    def _parse_result_sse(cls, body: str) -> str:
        events: list[tuple[str, str]] = []
        event_name = "message"
        data_lines: list[str] = []

        def finish_event() -> None:
            nonlocal event_name, data_lines
            if data_lines or event_name != "message":
                events.append((event_name, "\n".join(data_lines)))
            event_name = "message"
            data_lines = []

        normalized = body.replace("\r\n", "\n").replace("\r", "\n")
        for line in normalized.split("\n"):
            if line == "":
                finish_event()
                continue
            if line.startswith(":"):
                continue
            field, separator, value = line.partition(":")
            if not separator:
                value = ""
            elif value.startswith(" "):
                value = value[1:]
            if field == "event":
                event_name = value
            elif field == "data":
                data_lines.append(value)
        finish_event()

        complete_events = [data for name, data in events if name == "complete"]
        if not complete_events:
            error_events = [data for name, data in events if name == "error"]
            if error_events:
                detail = cls._safe_error_detail(error_events[-1])
                raise OCRInferenceFailed(f"Hugging Face OCR Space inference failed: {detail}")
            raise OCRInvalidResponse("Hugging Face OCR Space returned no complete SSE event")
        try:
            payload = httpx.Response(200, content=complete_events[-1]).json()
        except ValueError as exc:
            raise OCRInvalidResponse("Hugging Face OCR Space returned invalid SSE JSON") from exc
        if not isinstance(payload, list) or len(payload) != 1 or not isinstance(payload[0], dict):
            raise OCRInvalidResponse("Hugging Face OCR Space returned an invalid OCR output")
        output = payload[0]
        text = output.get("text")
        if not isinstance(text, str) or output.get("done") is not True:
            raise OCRInvalidResponse("Hugging Face OCR Space returned an invalid final OCR output")
        # The Space may include generated Markdown image references alongside
        # its text. They are not OCR content and should not be stored as such.
        text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text).strip()
        return text

    @staticmethod
    def _safe_error_detail(data: str) -> str:
        """Keep useful upstream error text while excluding URLs, credentials and paths."""
        value = data.strip()
        if not value:
            return "the Space returned no error details"
        try:
            parsed = httpx.Response(200, content=value).json()
            if isinstance(parsed, str):
                value = parsed.strip()
            elif isinstance(parsed, dict):
                value = str(parsed.get("message") or parsed.get("error") or "")
            else:
                value = ""
        except ValueError:
            pass
        value = " ".join(value.split())
        value = re.sub(r"https?://\S+", "[URL]", value, flags=re.IGNORECASE)
        value = re.sub(r"(?i)(bearer\s+|token[=: ]+|password[=: ]+)\S+", r"\1[REDACTED]", value)
        value = re.sub(r"(?i)([A-Z]:\\|/)(?:[^\s:'\"]+[\\/])*[^\s:'\"]*", "[path]", value)
        value = re.sub(r"[\r\n\x00-\x1f\x7f]", " ", value)
        value = " ".join(value.split())[:300]
        return value or "the Space returned no safe error details"


class AnprGradioOCRClient:
    """External ANPR Gradio Space adapter for vehicle number-plate recognition."""

    provider_name = "anpr_gradio"
    API_NAME = "/recognize_license_plate"
    NO_PLATE_MARKERS = (
        "không phát hiện được biển số",
        "không phát hiện được biển số trong ảnh",
        "khong phat hien duoc bien so",
        "no license plate detected",
        "no plate detected",
    )
    PREFIX_RE = re.compile(r"[Bb]iển\s*số\s*:?\s*(.+)")
    _executor: ClassVar[ThreadPoolExecutor] = ThreadPoolExecutor(
        max_workers=4, thread_name_prefix="vehicle-iq-anpr-gradio"
    )

    def __init__(
        self,
        space_url: str,
        api_name: str = API_NAME,
        timeout_seconds: float | None = None,
        max_retries: int = 2,
        client_factory=None,
    ):
        self.space_url = space_url.rstrip("/")
        self.api_name = api_name
        self.timeout_seconds = timeout_seconds if timeout_seconds is not None else float(settings.ocr_timeout_seconds)
        self.max_retries = max_retries
        self._client_factory = client_factory or self._default_client_factory

    @staticmethod
    def _default_client_factory(space_url: str):
        from gradio_client import Client

        return Client(space_url)

    def recognize(self, content: bytes, filename: str, content_type: str) -> OCRRecognition:
        if content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise OCRInvalidResponse("ANPR Space received an unsupported image type")
        suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[content_type]
        temp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as image_file:
                image_file.write(content)
                temp_path = image_file.name
            return self._recognize_with_retry(temp_path)
        finally:
            if temp_path is not None:
                Path(temp_path).unlink(missing_ok=True)

    def _recognize_with_retry(self, image_path: str) -> OCRRecognition:
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                return self._predict_once(image_path)
            except OCRServiceUnavailable as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
        assert last_error is not None
        raise last_error

    def _predict_once(self, image_path: str) -> OCRRecognition:
        future = self._executor.submit(self._call_space, image_path)
        try:
            crop, text = future.result(timeout=self.timeout_seconds)
        except ExecutorTimeoutError:
            future.cancel()
            raise OCRServiceUnavailable("ANPR Space request timed out") from None
        except Exception as exc:
            if isinstance(exc, (OCRServiceUnavailable, OCRInvalidResponse, OCRNoPlateDetected, OCRUnreadableText, OCRInferenceFailed)):
                raise
            raise OCRServiceUnavailable(f"ANPR Space request failed ({type(exc).__name__}).") from None
        return self._parse_result(crop, text)

    def _call_space(self, image_path: str):
        client = self._client_factory(self.space_url)
        try:
            from gradio_client import handle_file

            result = client.predict(handle_file(image_path), api_name=self.api_name)
        finally:
            try:
                client.close()
            except Exception:
                pass
        if not isinstance(result, (tuple, list)) or len(result) != 2:
            raise OCRInvalidResponse("ANPR Space returned an invalid response shape")
        return result[0], result[1]

    @classmethod
    def _parse_result(cls, crop, text) -> OCRRecognition:
        if not isinstance(text, str):
            raise OCRInvalidResponse("ANPR Space returned an invalid OCR output")
        folded = text.strip().casefold()
        if any(marker in folded for marker in cls.NO_PLATE_MARKERS):
            raise OCRNoPlateDetected("No vehicle number plate was detected in the image.")
        match = cls.PREFIX_RE.search(text)
        candidate = match.group(1) if match else text
        normalized = cls._normalize(candidate)
        if not normalized:
            raise OCRUnreadableText("ANPR Space returned unreadable plate text.")
        return OCRRecognition(text=normalized, provider=cls.provider_name)

    @staticmethod
    def _normalize(value: str) -> str:
        text = re.sub(r"\s+", " ", value).strip()
        text = re.sub(r"[^A-Za-z0-9 ]", "", text)
        return " ".join(text.upper().split())
