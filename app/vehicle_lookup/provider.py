from datetime import date, datetime
import logging
import re
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx

from app.core.config import settings
from app.core.http import ExternalResponseTooLarge, request_with_response_limit
from app.schemas.vehicle_lookup import VehicleRegistrationDetails


logger = logging.getLogger(__name__)


class VehicleLookupError(Exception):
    """A registration lookup provider failed to return usable data."""


class VehicleLookupUnavailable(VehicleLookupError):
    """The configured provider could not be reached or is temporarily unavailable."""


class VehicleLookupAuthenticationError(VehicleLookupUnavailable):
    """The configured candidate rejected authentication."""


class VehicleLookupRejected(VehicleLookupError):
    """The provider rejected the registration lookup request."""


class VehicleLookupInvalidResponse(VehicleLookupError):
    """The provider response did not match the supported JSON shape."""


class VehicleRegistrationProvider(Protocol):
    provider_name: str

    def lookup(self, registration_number: str) -> VehicleRegistrationDetails:
        """Return only vehicle facts actually supplied by an authorized provider."""


# Values treated as "missing" rather than valid data. "NA"/"" from the GB
# Systems API must never be surfaced as real vehicle facts.
_MISSING = (None, "", "NA", "n/a", "N/A", "na", "-", "--")

# Failure words that a provider may use in a `status`/`success`/`message`
# field to signal the lookup did not succeed.
_FAILURE_WORDS = frozenset({
    "error",
    "failed",
    "failure",
    "not_found",
    "invalid_registration",
    "unauthorized",
    "rejected",
    "notfound",
    "no_data",
})

_REGISTRATION = re.compile(
    r"^(?:[A-Z]{2}[0-9]{2}[A-Z]{0,3}[0-9]{1,4}|[0-9]{2}BH[0-9]{4}[A-Z]{1,2})$"
)


class VehicleDetailsHTTPProvider:
    """HTTP adapter for the VehicleX vehicle-details API (primary provider).

    Endpoint: GET <base_url>?regn=<registration_number>

    The response parser uses a strict allowlist and never persists the raw
    payload. No authorization header is sent because none is documented in the
    project. Sensitive fields (owner/father names, chassis and engine numbers,
    policy numbers) are never extracted.
    """

    provider_name = "vehiclex_candidate"

    _REGISTRATION = _REGISTRATION

    _ALIASES = {
        "make": {"make", "manufacturer", "manufacturername", "makerdescription", "brand", "flamakerdesc", "manfname"},
        "model": {"model", "modeldesc", "modeldescription", "vehiclemodel", "flamodeldesc", "modelname"},
        "variant": {"variant", "modelvariant", "version", "flavariant", "versionname"},
        "fuel_type": {"fuel", "fueltype", "fueltypedescription", "flafueltypedesc"},
        "registration_date": {"registrationdate", "dateofregistration", "regdate", "regndt", "vehicleregiat"},
        "manufacturing_year": {"manufacturingyear", "manufacturedyear", "manufactureyear", "mfgyear", "manuyr", "regyear"},
        "vehicle_class": {"vehicleclass", "vehclass", "class", "vhclassdesc"},
        "registration_valid_until": {"registrationvaliduntil", "registrationvalidity", "regvalidupto"},
        "rto": {"rto", "rtoname", "rtooffice"},
        "fitness_expiry": {"fitupto", "fitnessexpiry", "fitnessvaliduntil"},
        "puc_expiry": {"pucvaliduntil", "puccupto", "pucexpiry"},
        "insurance_expiry": {"insuranceexpiry", "insurancevaliduntil", "insuranceupto", "insurancevalidupto"},
        "blacklisted": {"blacklisted", "blackliststatus", "isblacklisted", "blacklistflag"},
        "engine_cc": {"enginecc", "cubiccap", "flacubiccap", "enginecapacity"},
        "seats": {"seats", "seatcap", "flaseatcap", "seatingcapacity"},
        "max_power_bhp": {"maxpowerbhp", "maxpower", "bhp", "maxpowerhp", "flamaxpowerbhp"},
        "transmission": {"transmission", "transmissiontype", "gearbox", "flatransmission"},
        "owner_count": {"ownercount", "owner", "owners", "flaownercount"},
        "mileage_kmpl": {"mileagekmpl", "mileage", "fuelfefficiency", "kmpl", "flamileage"},
    }

    _CONTAINERS = {"data", "result", "vehicle", "vehicledetails", "response", "details"}
    _VEHICLE_CONTAINERS = {"vehicle", "insurance"}
    # VehicleX provider-specific success status codes. These are NOT HTTP status
    # codes and must not be interpreted using generic HTTP semantics.
    _VEHICLEX_SUCCESS_STATUSES = {100}

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("Vehicle lookup URL must be an HTTPS URL without credentials.")
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    def lookup(self, registration_number: str) -> VehicleRegistrationDetails:
        normalized = re.sub(r"[\s-]", "", registration_number).upper()
        if not self._REGISTRATION.fullmatch(normalized):
            raise VehicleLookupRejected("Registration number has an unsupported format.")
        try:
            with httpx.Client(timeout=httpx.Timeout(self.timeout_seconds), transport=self.transport) as client:
                response = request_with_response_limit(
                    client,
                    "GET",
                    self.base_url,
                    max_bytes=settings.max_external_response_bytes,
                    params={"regn": normalized},
                )
        except ExternalResponseTooLarge:
            logger.warning("Vehicle lookup provider response exceeded the allowed size.")
            raise VehicleLookupInvalidResponse("Vehicle registration provider response exceeded the allowed size.") from None
        except httpx.TimeoutException:
            logger.exception("Vehicle lookup provider timed out.", extra={"timeout_seconds": self.timeout_seconds})
            raise VehicleLookupUnavailable("Vehicle registration provider timed out.") from None
        except httpx.RequestError as exc:
            logger.exception("Vehicle lookup provider request error.", extra={"exception_class": type(exc).__name__})
            raise VehicleLookupUnavailable("Vehicle registration provider is unavailable.") from None

        logger.debug("Vehicle lookup provider HTTP response received", extra={"http_status": response.status_code, "content_length": len(response.content) if response.content else 0})

        if response.status_code in {401, 403}:
            logger.warning("Vehicle lookup provider HTTP authentication failed (status=%s).", response.status_code)
            raise VehicleLookupAuthenticationError("Vehicle registration provider authentication failed.")
        if response.status_code == 429 or response.status_code >= 500:
            logger.warning("Vehicle lookup provider HTTP error (status=%s).", response.status_code)
            raise VehicleLookupUnavailable("Vehicle registration provider is unavailable.")
        if response.status_code in {400, 404, 422}:
            logger.debug("Vehicle lookup provider rejected the lookup (status=%s).", response.status_code)
            raise VehicleLookupRejected("Vehicle registration provider rejected the lookup.")
        if not response.is_success:
            logger.debug("Vehicle lookup provider returned HTTP error (status=%s).", response.status_code)
            raise VehicleLookupInvalidResponse("Vehicle registration provider returned an HTTP error.")
        try:
            payload = response.json()
        except ValueError:
            logger.debug("Vehicle lookup provider returned malformed JSON")
            raise VehicleLookupInvalidResponse("Vehicle registration provider returned malformed JSON.") from None
        if not isinstance(payload, dict):
            logger.debug("Vehicle lookup provider returned non-dict JSON", extra={"json_type": type(payload).__name__})
            raise VehicleLookupInvalidResponse("Vehicle registration provider returned an unexpected response.")
        if self._is_error_envelope(payload):
            logger.debug("Vehicle lookup provider error envelope detected")
            raise VehicleLookupRejected("Vehicle registration provider did not complete the lookup.")

        fields = self._extract_fields(payload)
        logger.debug("Extracted fields from provider response", extra={"non_null_fields": sum(1 for v in fields.values() if v is not None)})
        if not any(value is not None for value in fields.values()):
            logger.debug("No supported vehicle details extracted from provider response")
            raise VehicleLookupInvalidResponse("Vehicle registration provider returned no supported vehicle details.")
        fields["registration_number"] = normalized
        try:
            result = VehicleRegistrationDetails.model_validate(fields)
            logger.info("Vehicle lookup successful", extra={"provider": self.provider_name})
            return result
        except Exception:
            logger.debug("Vehicle registration details validation failed")
            raise VehicleLookupInvalidResponse("Vehicle registration provider returned invalid supported fields.") from None

    @classmethod
    def _is_error_envelope(cls, payload: dict[str, Any]) -> bool:
        """Return True when the payload signals the lookup did not succeed.

        Raises ``VehicleLookupAuthenticationError`` / ``VehicleLookupUnavailable``
        for statuses that indicate those specific conditions.
        """
        if payload.get("success") is False or payload.get("ok") is False:
            logger.debug("Error envelope: success/ok is False")
            return True
        if payload.get("error") not in (None, False, ""):
            logger.debug("Error envelope: error field present")
            return True

        data = cls._top_level_data(payload)
        service_response = data.get("serviceResponse") if isinstance(data, dict) else None

        status_candidates: list[Any] = [payload.get("status"), payload.get("code")]
        if isinstance(data, dict):
            status_candidates.append(data.get("status"))
        if isinstance(service_response, dict):
            status_candidates.append(service_response.get("status"))
            status_candidates.append(service_response.get("code"))

        logger.debug("Evaluating status candidates", extra={"candidates": status_candidates})

        for candidate in status_candidates:
            if isinstance(candidate, bool):
                # VehicleX uses boolean True for success; False is an explicit failure.
                if candidate is False:
                    logger.debug("Error envelope: boolean status is False")
                    return True
                continue
            if isinstance(candidate, int):
                if candidate in cls._VEHICLEX_SUCCESS_STATUSES:
                    continue
                if candidate in {401, 403}:
                    logger.warning("Vehicle lookup provider authentication failed (body status=%s)", candidate)
                    raise VehicleLookupAuthenticationError("Vehicle registration provider authentication failed.")
                if candidate == 429 or candidate >= 500:
                    logger.warning("Vehicle lookup provider returned body-level status %s", candidate)
                    raise VehicleLookupUnavailable("Vehicle registration provider is unavailable.")
                if candidate not in {0, 1} and not 200 <= candidate < 300:
                    logger.debug("Error envelope: int status not in success range", extra={"candidate": candidate})
                    return True
            elif isinstance(candidate, str):
                folded = candidate.strip().casefold()
                if folded == "unauthorized":
                    logger.warning("Vehicle lookup provider authentication failed (body status=%s)", candidate)
                    raise VehicleLookupAuthenticationError("Vehicle registration provider authentication failed.")
                if folded in {"error", "failed", "failure", "not_found", "invalid_registration"}:
                    logger.debug("Error envelope: string status indicates rejection")
                    return True

        if isinstance(service_response, dict):
            description = service_response.get("description")
            if isinstance(description, str) and description.strip():
                folded = description.strip().casefold()
                if folded == "unauthorized":
                    logger.warning("Vehicle lookup provider authentication failed (description present)")
                    raise VehicleLookupAuthenticationError("Vehicle registration provider authentication failed.")
                if folded in {"error", "failed", "failure", "not_found", "invalid_registration"}:
                    logger.debug("Error envelope: description indicates rejection")
                    return True

        return False

    @staticmethod
    def _top_level_data(payload: dict[str, Any]) -> dict[str, Any] | None:
        for key, value in payload.items():
            if (
                isinstance(value, dict)
                and re.sub(r"[^a-z0-9]", "", str(key).casefold()) == "data"
            ):
                return value
        return None

    @classmethod
    def _extract_fields(cls, payload: dict[str, Any]) -> dict[str, Any]:
        contexts: list[dict[str, Any]] = []
        seen: set[int] = set()

        def add(mapping: Any) -> None:
            if isinstance(mapping, dict) and id(mapping) not in seen:
                seen.add(id(mapping))
                contexts.append(mapping)

        data = cls._top_level_data(payload)
        if isinstance(data, dict):
            service_response = data.get("serviceResponse")
            if isinstance(service_response, dict):
                results = service_response.get("results")
                if isinstance(results, list):
                    for result in results[:10]:
                        if isinstance(result, dict):
                            for key in cls._VEHICLE_CONTAINERS:
                                add(result.get(key))
            add(data)
        add(payload)

        # Backward-compatible traversal for older flat/nested shapes (lowest priority).
        cls._visit_payload(payload, add)

        normalized_items = [
            {re.sub(r"[^a-z0-9]", "", str(key).casefold()): value for key, value in mapping.items()}
            for mapping in contexts
        ]

        result: dict[str, Any] = {}
        for field, aliases in cls._ALIASES.items():
            raw = next(
                (
                    mapping[alias]
                    for mapping in normalized_items
                    for alias in aliases
                    if alias in mapping and mapping[alias] not in (None, "")
                ),
                None,
            )
            if raw is None:
                result[field] = None
            elif field in {"registration_date", "registration_valid_until", "fitness_expiry", "puc_expiry", "insurance_expiry"}:
                result[field] = cls._parse_date(raw)
            elif field == "manufacturing_year":
                result[field] = cls._parse_year(raw)
            elif field == "blacklisted":
                result[field] = cls._parse_bool(raw)
            else:
                result[field] = cls._safe_text(raw)
        return result

    @classmethod
    def _visit_payload(cls, value: Any, sink, depth: int = 0) -> None:
        if depth > 5:
            return
        if isinstance(value, dict):
            sink(value)
            for key, child in value.items():
                normalized_key = re.sub(r"[^a-z0-9]", "", str(key).casefold())
                if normalized_key in cls._CONTAINERS or isinstance(child, (dict, list)):
                    cls._visit_payload(child, sink, depth=depth + 1)
        elif isinstance(value, list):
            for child in value[:10]:
                cls._visit_payload(child, sink, depth=depth + 1)

    @staticmethod
    def _safe_text(value: Any) -> str | None:
        if not isinstance(value, (str, int, float)) or isinstance(value, bool):
            return None
        text = str(value).strip()
        return text[:120] or None

    @staticmethod
    def _parse_date(value: Any) -> date | None:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        if not isinstance(value, str):
            return None
        text = value.strip()
        for pattern in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%y", "%d/%m/%Y", "%d-%b-%Y", "%d/%b/%Y"):
            try:
                return datetime.strptime(text, pattern).date()
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
        except ValueError:
            return None

    @staticmethod
    def _parse_year(value: Any) -> int | None:
        match = re.search(r"(?:19|20|21)[0-9]{2}", str(value))
        return int(match.group()) if match else None

    @staticmethod
    def _parse_bool(value: Any) -> bool | None:
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in {0, 1}:
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized in {"true", "yes", "y", "1", "blacklisted"}:
                return True
            if normalized in {"false", "no", "n", "0", "clear", "not blacklisted"}:
                return False
        return None


class GBSystemsHTTPProvider:
    """HTTP adapter for the GB Systems vehicle-registration API (fallback).

    Endpoint: GET <base_url>?rc=<registration_number>

    The response parser uses a strict allowlist and never persists the raw
    payload. No authorization header is sent because none is documented in the
    project. Sensitive fields (owner/father names, chassis and engine numbers,
    policy numbers) are never extracted.
    """

    provider_name = "gb_systems"

    _REGISTRATION = _REGISTRATION

    # Schema field -> set of normalized (lowercase, non-alphanumeric-stripped)
    # aliases accepted for that field.
    _FIELD_ALIASES = {
        "registration_number": {"regno", "reg_no", "regn_no", "registrationnumber", "regnum"},
        "make": {"maker", "make", "manufacturer", "manfname"},
        "model": {"makermodal", "maker_modal", "makermodel", "model", "modal"},
        "variant": {"variant", "version"},
        "fuel_type": {"fueltype", "fuel_type", "fuel"},
        "registration_date": {"regndt", "regn_dt", "regdate", "registrationdate"},
        "vehicle_class": {"vhclass", "vh_class", "vehicleclass", "class"},
        "rto": {"rto", "rtoname", "rtooffice"},
        "fitness_expiry": {"fitnessupto", "fitness_upto", "fitnessexpiry"},
        "puc_expiry": {"pucupto", "puc_upto", "puccupto", "pucexpiry"},
        "insurance_expiry": {"insuranceupto", "insurance_upto", "insuranceexpiry"},
        "engine_cc": {"cubiccap", "cubic_cap", "enginecc", "cc"},
        "seats": {"numberofseat", "number_of_seat", "seats", "seatingcapacity", "seatcapacity"},
        "tax_expiry": {"taxupto", "tax_upto", "taxexpiry"},
        "insurance_provider": {"insurancecompany", "insurance_company"},
        "insurance_expiry_status": {"insuranceexpiryin", "insurance_expiry_in"},
        "puc_expiry_status": {"pucexpiryin", "puc_expiry_in"},
        "body_type": {"bodytype", "body_type"},
        "cylinder_count": {"noofcyl", "no_of_cyl", "cylinders", "cylindercount"},
        "unladen_weight": {"unldwt", "unld_wt", "unladenweight"},
        "provider_reported_age": {"vehicleage", "vehicle_age"},
        "registration_state_code": {"rtocode", "rto_code"},
        "registration_status": {"status"},
        "blacklisted": {"blacklisted", "blackliststatus", "isblacklisted"},
    }

    _CONTAINERS = {"data", "result", "response", "details", "vehicle", "record", "info", "vehicledetails"}

    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("Vehicle lookup URL must be an HTTPS URL without credentials.")
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    def lookup(self, registration_number: str) -> VehicleRegistrationDetails:
        normalized = re.sub(r"[\s-]", "", registration_number).upper()
        if not self._REGISTRATION.fullmatch(normalized):
            raise VehicleLookupRejected("Registration number has an unsupported format.")
        try:
            with httpx.Client(timeout=httpx.Timeout(self.timeout_seconds), transport=self.transport) as client:
                response = request_with_response_limit(
                    client,
                    "GET",
                    self.base_url,
                    max_bytes=settings.max_external_response_bytes,
                    params={"rc": normalized},
                )
        except ExternalResponseTooLarge:
            logger.warning("Vehicle lookup provider response exceeded the allowed size.")
            raise VehicleLookupInvalidResponse("Vehicle registration provider response exceeded the allowed size.") from None
        except httpx.TimeoutException:
            logger.exception("Vehicle lookup provider timed out.", extra={"timeout_seconds": self.timeout_seconds})
            raise VehicleLookupUnavailable("Vehicle registration provider timed out.") from None
        except httpx.RequestError as exc:
            logger.exception("Vehicle lookup provider request error.", extra={"exception_class": type(exc).__name__})
            raise VehicleLookupUnavailable("Vehicle registration provider is unavailable.") from None

        logger.debug("Vehicle lookup provider HTTP response received", extra={"http_status": response.status_code, "content_length": len(response.content) if response.content else 0})

        if response.status_code in {401, 403}:
            logger.warning("Vehicle lookup provider HTTP authentication failed (status=%s).", response.status_code)
            raise VehicleLookupAuthenticationError("Vehicle registration provider authentication failed.")
        if response.status_code == 429 or response.status_code >= 500:
            logger.warning("Vehicle lookup provider HTTP error (status=%s).", response.status_code)
            raise VehicleLookupUnavailable("Vehicle registration provider is unavailable.")
        if response.status_code in {400, 404, 422}:
            logger.debug("Vehicle lookup provider rejected the lookup (status=%s).", response.status_code)
            raise VehicleLookupRejected("Vehicle registration provider rejected the lookup.")
        if not response.is_success:
            logger.debug("Vehicle lookup provider returned HTTP error (status=%s).", response.status_code)
            raise VehicleLookupInvalidResponse("Vehicle registration provider returned an HTTP error.")
        try:
            payload = response.json()
        except ValueError:
            logger.debug("Vehicle lookup provider returned malformed JSON")
            raise VehicleLookupInvalidResponse("Vehicle registration provider returned malformed JSON.") from None
        if not isinstance(payload, dict):
            logger.debug("Vehicle lookup provider returned non-dict JSON", extra={"json_type": type(payload).__name__})
            raise VehicleLookupInvalidResponse("Vehicle registration provider returned an unexpected response.")
        if self._is_error_envelope(payload):
            logger.debug("Vehicle lookup provider error envelope detected")
            raise VehicleLookupRejected("Vehicle registration provider did not complete the lookup.")

        fields = self._extract_fields(payload)
        logger.debug("Extracted fields from provider response", extra={"non_null_fields": sum(1 for v in fields.values() if v is not None)})
        if not any(value is not None for value in fields.values()):
            logger.debug("No supported vehicle details extracted from provider response")
            raise VehicleLookupInvalidResponse("Vehicle registration provider returned no supported vehicle details.")
        fields["registration_number"] = normalized
        try:
            result = VehicleRegistrationDetails.model_validate(fields)
            logger.info("Vehicle lookup successful", extra={"provider": self.provider_name})
            return result
        except Exception:
            logger.debug("Vehicle registration details validation failed")
            raise VehicleLookupInvalidResponse("Vehicle registration provider returned invalid supported fields.") from None

    @staticmethod
    def _key(value: Any) -> str:
        return re.sub(r"[^a-z0-9]", "", str(value).casefold())

    @classmethod
    def _is_error_envelope(cls, payload: dict[str, Any]) -> bool:
        """Return True when the payload signals the lookup did not succeed.

        Raises ``VehicleLookupAuthenticationError`` / ``VehicleLookupUnavailable``
        for statuses that indicate those specific conditions.
        """

        def visit(value: Any, depth: int = 0) -> bool:
            if depth > 5:
                return False
            if isinstance(value, dict):
                for key, child in value.items():
                    nk = cls._key(key)
                    if nk in {"success", "ok"}:
                        if child is False:
                            return True
                    elif nk in {"status", "code"}:
                        if isinstance(child, bool):
                            if child is False:
                                return True
                        elif isinstance(child, int):
                            if child in {401, 403}:
                                raise VehicleLookupAuthenticationError("Vehicle registration provider authentication failed.")
                            if child == 429 or child >= 500:
                                raise VehicleLookupUnavailable("Vehicle registration provider is unavailable.")
                            # Provider-specific success codes: 0, 1, 100,
                            # and any 2xx range.
                            if child not in {0, 1, 100} and not 200 <= child < 300:
                                return True
                        elif isinstance(child, str):
                            folded = child.strip().casefold()
                            if folded == "unauthorized":
                                raise VehicleLookupAuthenticationError("Vehicle registration provider authentication failed.")
                            if folded in _FAILURE_WORDS:
                                return True
                    elif nk == "error":
                        if isinstance(child, str) and child.strip():
                            return True
                        if isinstance(child, dict) and child:
                            return True
                    if isinstance(child, (dict, list)):
                        if visit(child, depth + 1):
                            return True
            elif isinstance(value, list):
                for item in value[:10]:
                    if visit(item, depth + 1):
                        return True
            return False

        return visit(payload)

    @classmethod
    def _extract_fields(cls, payload: dict[str, Any]) -> dict[str, Any]:
        contexts: list[dict[str, Any]] = []
        seen: set[int] = set()

        def add(mapping: Any) -> None:
            if isinstance(mapping, dict) and id(mapping) not in seen:
                seen.add(id(mapping))
                contexts.append(mapping)

        cls._visit_payload(payload, add)

        normalized_items = [
            {cls._key(key): value for key, value in mapping.items()}
            for mapping in contexts
        ]

        result: dict[str, Any] = {}
        for field, aliases in cls._FIELD_ALIASES.items():
            raw = next(
                (
                    mapping[alias]
                    for mapping in normalized_items
                    for alias in aliases
                    if alias in mapping and mapping[alias] not in _MISSING
                ),
                None,
            )
            if raw is None:
                result[field] = None
            elif field in {
                "registration_date",
                "fitness_expiry",
                "puc_expiry",
                "insurance_expiry",
                "tax_expiry",
            }:
                result[field] = cls._parse_date(raw)
            elif field in {"engine_cc", "seats", "cylinder_count"}:
                result[field] = cls._parse_int(raw)
            elif field in {"unladen_weight", "provider_reported_age"}:
                result[field] = cls._parse_number(raw)
            elif field == "blacklisted":
                result[field] = cls._parse_bool(raw)
            else:
                result[field] = cls._safe_text(raw)
        return result

    @classmethod
    def _visit_payload(cls, value: Any, sink, depth: int = 0) -> None:
        if depth > 5:
            return
        if isinstance(value, dict):
            sink(value)
            for key, child in value.items():
                if cls._key(key) in cls._CONTAINERS or isinstance(child, (dict, list)):
                    cls._visit_payload(child, sink, depth=depth + 1)
        elif isinstance(value, list):
            for child in value[:10]:
                cls._visit_payload(child, sink, depth=depth + 1)

    @staticmethod
    def _safe_text(value: Any) -> str | None:
        if not isinstance(value, (str, int, float)) or isinstance(value, bool):
            return None
        text = str(value).strip()
        return text[:120] or None

    @staticmethod
    def _parse_date(value: Any) -> date | None:
        if isinstance(value, datetime):
            return value.date()
        if isinstance(value, date):
            return value
        if not isinstance(value, str):
            return None
        text = value.strip()
        for pattern in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%y", "%d/%m/%Y", "%d-%b-%Y", "%d/%b/%Y"):
            try:
                return datetime.strptime(text, pattern).date()
            except ValueError:
                continue
        try:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
        except ValueError:
            return None

    @staticmethod
    def _parse_int(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        match = re.search(r"\d+", str(value))
        return int(match.group()) if match else None

    @staticmethod
    def _parse_number(value: Any) -> int | float | None:
        if isinstance(value, bool):
            return None
        match = re.search(r"\d+(?:\.\d+)?", str(value))
        if not match:
            return None
        text = match.group()
        return float(text) if "." in text else int(text)

    @staticmethod
    def _parse_bool(value: Any) -> bool | None:
        if isinstance(value, bool):
            return value
        if isinstance(value, int) and value in {0, 1}:
            return bool(value)
        if isinstance(value, str):
            normalized = value.strip().casefold()
            if normalized in {"true", "yes", "y", "1", "blacklisted"}:
                return True
            if normalized in {"false", "no", "n", "0", "clear", "not blacklisted"}:
                return False
        return None


def _failure_record(provider: VehicleRegistrationProvider, exc: VehicleLookupError) -> dict[str, str]:
    """Classify a provider failure into a non-sensitive, serializable record."""
    if isinstance(exc, VehicleLookupAuthenticationError):
        reason = "authentication_failed"
    elif isinstance(exc, VehicleLookupUnavailable):
        reason = "unavailable"
    elif isinstance(exc, VehicleLookupRejected):
        reason = "rejected"
    else:
        reason = "invalid_response"
    return {"provider": provider.provider_name, "reason": reason}


class FallbackRegistrationProvider:
    """Primary (VehicleX) registration lookup with a GB Systems fallback.

    Tries ``primary`` first and returns its result immediately on success so a
    valid primary record is never overwritten. On any registered lookup failure
    (HTTP 404, empty/unparseable response, quota exhaustion, provider rejection,
    timeout or connection failure) it tries ``fallback`` exactly once.

    The winning provider's name is exposed on :attr:`provider_name`. When both
    providers fail, :class:`VehicleLookupUnavailable` is raised and each
    provider's failure is recorded on :attr:`failures` (provider name + reason,
    never raw payload data).
    """

    def __init__(self, primary: VehicleRegistrationProvider, fallback: VehicleRegistrationProvider) -> None:
        self._primary = primary
        self._fallback = fallback
        self.provider_name: str = primary.provider_name
        self.failures: list[dict[str, str]] = []

    @property
    def primary(self) -> VehicleRegistrationProvider:
        return self._primary

    @property
    def fallback(self) -> VehicleRegistrationProvider:
        return self._fallback

    def lookup(self, registration_number: str) -> VehicleRegistrationDetails:
        self.failures = []
        for provider in (self._primary, self._fallback):
            try:
                details = provider.lookup(registration_number)
                self.provider_name = provider.provider_name
                return details
            except VehicleLookupError as exc:
                self.failures.append(_failure_record(provider, exc))
        self.provider_name = self._fallback.provider_name
        reasons = ", ".join(f"{f['provider']}:{f['reason']}" for f in self.failures)
        raise VehicleLookupUnavailable(
            f"Vehicle registration lookup failed across all configured providers ({reasons})."
        )


def get_vehicle_registration_provider() -> VehicleRegistrationProvider | None:
    """Return the VehicleX primary provider (with GB Systems fallback) when enabled."""
    if not settings.vehicle_lookup_enabled:
        return None
    primary = VehicleDetailsHTTPProvider(
        settings.vehicle_lookup_base_url,
        timeout_seconds=settings.vehicle_lookup_timeout_seconds,
    )
    if not settings.vehicle_lookup_fallback_enabled:
        return primary
    fallback = GBSystemsHTTPProvider(
        settings.vehicle_lookup_fallback_base_url,
        timeout_seconds=settings.vehicle_lookup_fallback_timeout_seconds,
    )
    return FallbackRegistrationProvider(primary, fallback)
