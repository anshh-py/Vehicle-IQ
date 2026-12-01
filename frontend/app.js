(() => {
  'use strict';

  // Base of the FastAPI backend. Defaults to the current page origin, so local
  // development (where FastAPI serves this frontend) hits the local backend.
  // A deployment such as Vercel can override this by exposing
  // VEHICLE_IQ_API_BASE as window.__VEHICLE_IQ_API_BASE__ before this script
  // runs; the value is used as-is with trailing slashes stripped.
  const API_BASE = (window.__VEHICLE_IQ_API_BASE__ || window.location.origin).replace(/\/+$/, '');
  const API = `${API_BASE}/api/v1/assessments`;
  const LOOKUP_API = `${API_BASE}/api/v1/vehicle`;
  const LOOKUP_DEMO = {
    status: 'available',
    registration_number: 'RJ29CA2093',
    vehicle_specs: {
      rto: 'Jaipur', make: 'Maruti Suzuki', model: 'Swift', variant: 'ZXI',
      fuel_type: 'Petrol', vehicle_class: 'LMV', transmission: 'Manual',
      engine_cc: 1197, seats: 5, max_power_bhp: 89, mileage_kmpl: 22.3,
      owner_count: 1,
    },
    dates: {
      registration_date: '2021-04-12', fitness_date: '2026-04-11',
      puc_date: '2024-10-15', insurance_expiry: '2024-06-30',
    },
    fastag: {
      status: 'available', provider: 'vehiclex_candidate',
      issuing_bank: 'HDFC Bank', issue_date: '2021-05-01', vehicle_class: 'LMV',
    },
    challan: {
      status: 'available', provider: 'challan_candidate', records: 0,
      total_amount_inr: 0, pending_amount_inr: 0, unpaid_count: 0,
    },
  };
  const form = document.getElementById('inspection-form');
  const photoInput = document.getElementById('photo-input');
  const photoGrid = document.getElementById('photo-grid');
  const overlay = document.getElementById('inspection-overlay');
  let photos = [];
  let photoCategories = [];
  let previewUrls = [];
  let assessmentId = null;
  let imageIds = [];
  let selectedImageId = null;
  const ocrResultsByImage = {};
  // OCR image chosen automatically from the upload-time selection (the photo the
  // user tagged, or the first suitable image). Used to auto-run OCR in the
  // workflow instead of requiring a redundant post-upload selection step.
  let autoOcrImageId = null;
  let latestWorkflow = null;
  let pricingVehicle = null;
  let workflowAssessmentId = null;
  let sampleReportActive = false;
  let routeLoadSequence = 0;

  const $ = id => document.getElementById(id);
  function decodeHtmlEntities(str) {
    let value = String(str == null ? '' : str);
    // Decode HTML character references at this single text boundary. Loop until
    // stable so single- or double-encoded provider/DB strings render as normal
    // text; decoding happens on a detached textarea, never on the live DOM, so
    // it cannot execute markup or leak into attributes.
    for (let i = 0; i < 3; i += 1) {
      if (!value.includes('&')) return value;
      const el = document.createElement('textarea');
      el.innerHTML = value;
      const decoded = el.value;
      if (decoded === value) return value;
      value = decoded;
    }
    return value;
  }
  const node = (tag, className, text) => {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== undefined && text !== null) item.textContent = decodeHtmlEntities(String(text));
    return item;
  };

  function setMessage(target, message) {
    target.textContent = message;
    target.hidden = !message;
  }

  function normalizeRegistration(value) {
    return String(value || '').trim().replace(/\s+/g, '').toUpperCase();
  }

  function isSupportedRegistration(value) {
    return /^[A-Z]{2}[0-9]{1,2}[A-Z]{1,4}[0-9]{1,4}$/.test(value)
      || /^[0-9]{2}BH[0-9]{4}[A-Z]{1,2}$/.test(value);
  }

  function workflowHasOcrCandidate(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const registration = report.registration_ocr_assessment || {};
    // candidate and needs_review are both unverified OCR hypotheses that
    // require explicit user confirmation before any vehicle lookup.
    return registration.status === 'candidate' || registration.status === 'needs_review';
  }

  function workflowLacksUsableRegistration(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const registration = report.registration_ocr_assessment || {};
    // No usable registration hypothesis was derived from OCR (empty, invalid,
    // or inconclusive text): manual input is required before any lookup.
    return registration.status !== 'candidate' && registration.status !== 'needs_review';
  }

  function ocrRegistrationCandidate(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const registration = report.registration_ocr_assessment || {};
    if (registration.status !== 'candidate' && registration.status !== 'needs_review') return '';
    return normalizeRegistration(registration.normalized_candidate || '');
  }

  function ocrRegistrationEvidence(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const registration = report.registration_ocr_assessment || {};
    if (registration.status !== 'candidate' && registration.status !== 'needs_review') return null;
    const candidate = normalizeRegistration(registration.normalized_candidate || '');
    if (!candidate) return null;
    return {
      candidate,
      confidence: typeof registration.confidence === 'number' ? registration.confidence : null,
      sourceImageId: registration.source_image_id || null,
    };
  }

  function requestError(message, status) {
    const error = new Error(message);
    error.status = status;
    return error;
  }

  function fetchWithTimeout(url, options, timeoutMs) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), timeoutMs);
    return fetch(url, { ...options, signal: controller.signal })
      .finally(() => window.clearTimeout(timer));
  }

  function showPage(name) {
    document.querySelectorAll('[data-route-page]').forEach(page => {
      page.hidden = page.dataset.routePage !== name;
    });
    document.body.dataset.page = name;
    const titles = {
      landing: 'Vehicle IQ — Inspect with more clarity',
      inspect: 'Start an inspection — Vehicle IQ',
      inspection: 'Review in progress — Vehicle IQ',
      report: 'Your inspection report — Vehicle IQ',
      how: 'How it works — Vehicle IQ',
      lookup: 'Vehicle Lookup — Vehicle IQ',
      error: 'Review unavailable — Vehicle IQ',
    };
    document.title = titles[name] || titles.error;
  }

  function showRouteError(title, message, { continuePath = '' } = {}) {
    showPage('error');
    $('route-error-title').textContent = title;
    $('route-error-copy').textContent = message;
    $('route-continue').hidden = !continuePath;
    if (continuePath) $('route-continue').href = continuePath;
  }

  function updatePhotoPreview() {
    previewUrls.forEach(url => URL.revokeObjectURL(url));
    previewUrls = [];
    photoGrid.replaceChildren();
    $('photo-count').innerHTML = '';
    $('photo-count').append(document.createTextNode(String(photos.length)), node('i', '', ' / 10'));
    photos.forEach((photo, index) => {
      const card = node('div', 'photo-thumb');
      const image = document.createElement('img');
      image.src = URL.createObjectURL(photo);
      image.alt = `Selected car photo ${index + 1}: ${photo.name}`;
      previewUrls.push(image.src);
      const remove = node('button', 'photo-remove', '×');
      remove.type = 'button';
      remove.setAttribute('aria-label', `Remove photo ${index + 1}`);
      remove.addEventListener('click', () => {
        photos = photos.filter((_, photoIndex) => photoIndex !== index);
        photoCategories = photoCategories.filter((_, photoIndex) => photoIndex !== index);
        updatePhotoPreview();
      });
      const categoryLabel = node('label', 'photo-category-field');
      categoryLabel.append(node('span', '', 'Photo type'));
      const category = document.createElement('select');
      category.setAttribute('aria-label', `Photo ${index + 1} type`);
      [
        ['', 'Choose type'],
        ['vehicle_exterior', 'Vehicle exterior'],
        ['vehicle_interior', 'Vehicle interior'],
        ['damage_closeup', 'Damage close-up'],
        ['registration_plate', 'Registration plate'],
        ['document', 'Document'],
        ['unknown', 'Not sure'],
      ].forEach(([value, label]) => {
        const option = node('option', '', label);
        option.value = value;
        category.append(option);
      });
      category.value = photoCategories[index] ?? '';
      category.addEventListener('change', () => { photoCategories[index] = category.value; });
      categoryLabel.append(category);
      card.append(image, node('span', 'photo-thumb-name', photo.name), categoryLabel, remove);
      photoGrid.append(card);
    });
  }

  function addPhotos(fileList) {
    const incoming = [...fileList];
    const acceptedTypes = new Set(['image/jpeg', 'image/png', 'image/webp']);
    const invalid = incoming.find(file => !acceptedTypes.has(file.type));
    if (invalid) {
      setMessage($('form-message'), `${invalid.name} is not a JPEG, PNG, or WebP image.`);
      return;
    }
    if (photos.length + incoming.length > 10) {
      setMessage($('form-message'), 'Choose up to 10 photos for one inspection.');
      return;
    }
    setMessage($('form-message'), '');
    photos = [...photos, ...incoming];
    photoCategories = [...photoCategories, ...incoming.map(() => '')];
    updatePhotoPreview();
  }

  photoInput.addEventListener('change', event => {
    addPhotos(event.target.files);
    photoInput.value = '';
  });
  const dropZone = $('upload-zone');
  dropZone.addEventListener('dragover', event => {
    event.preventDefault();
    dropZone.classList.add('drag-over');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
  dropZone.addEventListener('drop', event => {
    event.preventDefault();
    dropZone.classList.remove('drag-over');
    addPhotos(event.dataTransfer.files);
  });

  async function post(path, { json, file, imageType, timeoutMs = 60_000 } = {}) {
    const headers = {};
    const options = { method: 'POST', headers };
    if (file) {
      const body = new FormData();
      body.append('file', file, file.name);
      if (imageType) body.append('image_type', imageType);
      options.body = body;
    } else {
      headers['Content-Type'] = 'application/json';
      options.body = JSON.stringify(json ?? {});
    }

    let response;
    try {
      response = await fetchWithTimeout(`${API}${path}`, options, timeoutMs);
    } catch (error) {
      if (error?.name === 'AbortError') {
        throw requestError('This step took too long. Check its status and try again.', 504);
      }
      throw new Error('We could not connect. Check that the inspection service is available, then try again.');
    }
    let data = null;
    try { data = await response.json(); } catch { /* handled as a generic response below */ }
    if (!response.ok) {
      if (response.status === 401) throw requestError('This demo is not available with the current server configuration.', 401);
      if (response.status === 413) throw requestError('One of the photos is larger than the allowed size.', 413);
      if (response.status === 422 && file) throw requestError('One of the selected files is not a supported image. Choose a JPEG, PNG, or WebP photo.', 422);
      if (response.status === 422 && path.endsWith('/price-estimates')) throw requestError('Check the vehicle details and try the price estimate again.', 422);
      if (response.status === 422) throw requestError('Check the registration and asking price details, then try again.', 422);
      if (response.status === 409 && path.endsWith('/registration-number')) throw requestError('A registration number is already saved for this assessment. It was not changed.', 409);
      if (response.status === 404) throw requestError('This review could not be found. Start a new inspection and try again.', 404);
      if (response.status === 429) throw requestError('Please wait a moment before trying again.', 429);
      if (response.status === 503 || response.status === 504 || response.status === 502) throw requestError('One or more inspection services are temporarily unavailable. Your results will show which parts completed.', response.status);
      throw requestError('We could not complete that step. Please try again.', response.status);
    }
    return data;
  }

  async function get(path, { allow404 = false } = {}) {
    let response;
    try {
      response = await fetchWithTimeout(`${API}${path}`, {}, 45_000);
    } catch (error) {
      if (error?.name === 'AbortError') {
        throw requestError('Loading this review took too long. Please try again.', 504);
      }
      throw new Error('We could not connect. Check that the inspection service is available, then try again.');
    }
    if (allow404 && response.status === 404) return null;
    if (!response.ok) {
      const message = response.status === 401
        ? 'This demo is not available with the current server configuration.'
        : response.status === 404
          ? 'This review could not be found. Start a new inspection and try again.'
          : response.status === 429
            ? 'Please wait a moment before trying again.'
            : 'We could not load this review. Please try again.';
      throw requestError(message, response.status);
    }
    try {
      return await response.json();
    } catch {
      throw new Error('The review response could not be read. Please try again.');
    }
  }

  async function getImageContent(assessmentIdValue, imageId) {
    try {
      const response = await fetchWithTimeout(
        `${API}/${encodeURIComponent(assessmentIdValue)}/images/${encodeURIComponent(imageId)}/content`,
        {},
        30_000,
      );
      if (!response.ok) return null;
      return await response.blob();
    } catch {
      return null;
    }
  }

  function showOverlay(message) {
    $('progress-value').textContent = '—';
    $('overlay-status').textContent = message;
    $('overlay-footnote').textContent = 'Timing varies with the number of photos and the detail in each image.';
    $('progress-bar').style.width = '';
    overlay.classList.remove('complete', 'error');
    overlay.classList.remove('closing');
    overlay.hidden = false;
    overlay.setAttribute('aria-hidden', 'false');
    document.body.classList.add('modal-open');
    overlay.focus();
  }

  function updateOverlay(message) {
    $('overlay-status').textContent = message;
  }

  const delay = milliseconds => new Promise(resolve => window.setTimeout(resolve, milliseconds));

  async function closeOverlay({ complete = false, message = '' } = {}) {
    if (complete) {
      overlay.classList.add('complete');
      $('progress-value').textContent = '100';
      $('overlay-status').textContent = message || 'Your review is ready';
      $('overlay-footnote').textContent = 'Inspection response received.';
      await delay(650);
    } else if (message) {
      overlay.classList.add('error');
      $('overlay-status').textContent = message;
      await delay(700);
    }
    overlay.classList.add('closing');
    await delay(220);
    overlay.hidden = true;
    overlay.classList.remove('closing');
    overlay.setAttribute('aria-hidden', 'true');
    overlay.classList.remove('complete', 'error');
    document.body.classList.remove('modal-open');
  }

  overlay.addEventListener('keydown', event => {
    if (event.key === 'Tab' || event.key === 'Escape') {
      event.preventDefault();
      overlay.focus();
    }
  });

  function setBusy(busy, label = 'Start my inspection') {
    const button = $('start-button');
    button.disabled = busy;
    button.querySelector('span:first-child').textContent = busy ? 'Preparing review…' : label;
  }

  function money(raw) {
    const amount = Number(raw);
    if (!Number.isFinite(amount)) return 'Unavailable';
    return new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(amount);
  }

  function resalePriceRange(raw) {
    const amount = Number(raw);
    if (!Number.isFinite(amount) || amount <= 0) return null;
    const lower = Math.floor(amount / 10000) * 10000;
    return `${money(lower)} – ${money(lower + 10000)}`;
  }

  function marketSourceLink(sourceUrl) {
    if (typeof sourceUrl !== 'string') return null;
    try {
      const parsed = new URL(sourceUrl);
      if (!['http:', 'https:'].includes(parsed.protocol) || !parsed.hostname || parsed.username || parsed.password) {
        return null;
      }
      const link = document.createElement('a');
      link.href = sourceUrl;
      link.target = '_blank';
      link.rel = 'noopener noreferrer';
      link.textContent = 'View listing';
      return link;
    } catch {
      return null;
    }
  }

  function marketPriceLabel(raw) {
    const amount = Number(raw);
    if (!Number.isFinite(amount) || amount <= 0) return null;
    if (amount >= 100000) {
      return `₹${(amount / 100000).toLocaleString('en-IN', {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
      })} lakh`;
    }
    return money(amount);
  }

  function setResultStatus(id, text, tone = '') {
    const badge = $(id);
    badge.textContent = text;
    if (tone) badge.dataset.tone = tone;
    else delete badge.dataset.tone;
  }

  function cleanStatus(status) {
    if (status === 'available') return ['Ready', ''];
    if (status === 'partial') return ['Some results', 'warn'];
    if (status === 'failed') return ['Could not complete', 'warn'];
    if (status === 'completed_with_findings') return ['Findings returned', ''];
    if (status === 'completed_no_findings') return ['No findings returned', ''];
    return ['Unavailable', 'muted'];
  }

  function appendFact(container, label, value) {
    const fact = node('div', 'vehicle-fact');
    fact.append(node('span', 'fact-label', label), node('span', 'fact-value', value || 'Not provided'));
    container.append(fact);
  }

  function deriveLookupState(workflow, submittedRegistration) {
    const report = workflow.stages?.report?.result?.report_data || {};
    const lookup = report.vehicle_details_lookup || {};
    const status = String(lookup.status || '').toLowerCase();
    const err = String(lookup.error_code || '');
    const hasDetails = !!(lookup.details && (lookup.details.registration_number || lookup.details.make || lookup.details.model));
    const manual = Boolean(submittedRegistration || report.assessment?.registration_number || report.assessment?.registration_number_source === 'manual' || lookup.source === 'manual' || lookup.details?.source === 'manual');
    // Successful lookup: provider returned usable vehicle details.
    if (status === 'available' || status === 'partial' || status === 'completed') {
      return { state: 'success', manual };
    }
    // Attempted but provider unavailable / failed / error.
    if (status === 'failed' || status === 'unavailable') {
      return { state: 'failed_provider_unavailable', manual };
    }
    if (err === 'provider_unavailable' || err === 'provider_failed' || err === 'lookup_failed' || err === 'lookup_storage_failed' || err === 'provider_disabled') {
      return { state: err === 'provider_disabled' ? 'skipped_no_candidate' : 'failed_provider_unavailable', manual };
    }
    // Attempted, provider returned no result.
    if (status === 'no_result' || status === 'no_match' || err === 'no_result' || err === 'no_match') {
      return { state: 'no_result', manual };
    }
    if (hasDetails) return { state: 'success', manual };
    // Not attempted: no valid registration candidate and no manual fallback.
    if (err === 'registration_not_found' || err === 'registration_needs_review' || err === 'invalid_registration') {
      return { state: 'skipped_no_candidate', manual };
    }
    if (manual) return { state: 'no_result', manual };
    return { state: 'skipped_no_candidate', manual };
  }

  function renderVehicle(workflow, submittedRegistration) {
    const content = $('vehicle-evidence');
    content.replaceChildren();
    const ocr = workflow.stages?.ocr || {};
    const report = workflow.stages?.report?.result?.report_data || {};
    const lookup = report.vehicle_details_lookup || {};
    const verifiedDetails = ['available', 'partial'].includes(lookup.status) ? (lookup.details || {}) : {};
    const submittedDetails = report.assessment?.vehicle_details || {};
    if (['available', 'partial'].includes(lookup.status)) {
      setResultStatus('vehicle-status', lookup.status === 'partial' ? 'Vehicle details partial' : 'Vehicle details available', lookup.status === 'partial' ? 'warn' : '');
    } else if (submittedDetails.make || submittedDetails.model || submittedDetails.brand) {
      setResultStatus('vehicle-status', 'Details supplied', '');
    } else if (lookup.status === 'failed') {
      setResultStatus('vehicle-status', 'Lookup failed', 'warn');
    } else if (lookup.error_code === 'provider_disabled') {
      setResultStatus('vehicle-status', 'Lookup disabled', 'muted');
    } else {
      setResultStatus('vehicle-status', 'Vehicle details unavailable', 'muted');
    }
    const facts = node('div', 'vehicle-facts');
    appendFact(facts, 'Registration reference', submittedRegistration || verifiedDetails.registration_number || report.assessment?.registration_number || 'Not provided');
    appendFact(facts, 'Photos submitted', sampleReportActive ? 'Illustrative sample' : `${imageIds.length}`);
    if (verifiedDetails.make || verifiedDetails.model) {
      appendFact(facts, 'Vehicle', [verifiedDetails.make, verifiedDetails.model, verifiedDetails.variant].filter(Boolean).join(' '));
      appendFact(facts, 'Year / fuel', [verifiedDetails.manufacturing_year, verifiedDetails.fuel_type].filter(Boolean).join(' · '));
      appendFact(facts, 'Specification source', 'vehicle_api');
      appendFact(facts, 'Vehicle class', verifiedDetails.vehicle_class || 'Not returned');
      appendFact(facts, 'Registration office', verifiedDetails.rto || 'Not returned');
    } else if (submittedDetails.make || submittedDetails.brand || submittedDetails.model) {
      appendFact(facts, 'Details provided', [submittedDetails.make || submittedDetails.brand, submittedDetails.model, submittedDetails.variant].filter(Boolean).join(' '));
      appendFact(facts, 'Year / fuel', [submittedDetails.registration_year || submittedDetails.year, submittedDetails.fuel_type || submittedDetails.fuel].filter(Boolean).join(' · '));
      appendFact(facts, 'Specification source', 'user_input');
    }
    content.append(facts);
    if (sampleReportActive) {
      content.append(node('p', 'quiet-copy', 'Synthetic demonstration: vehicle identity and OCR detail are illustrative, not from a real document.'));
      return;
    }
    const lookupMessages = {
      provider_disabled: 'Vehicle details lookup is disabled; no external lookup was made.',
      provider_unavailable: 'The vehicle details provider was unavailable. No registration details were retrieved.',
      provider_failed: 'The vehicle details provider did not return usable registration details.',
      lookup_failed: 'Vehicle details lookup could not be completed.',
      lookup_storage_failed: 'The lookup result could not be read or saved.',
      registration_not_found: 'No supported registration number was found in the photo text, so lookup was skipped.',
      registration_needs_review: 'The photo text did not provide a clear registration candidate, so lookup was skipped.',
      invalid_registration: 'The registration candidate was not in a supported format, so lookup was skipped.',
    };
    const lk = deriveLookupState(workflow, submittedRegistration);
    if (lk.state === 'success') {
      content.append(node('p', 'quiet-copy', lk.manual
        ? 'Registration supplied manually; the vehicle lookup subsequently succeeded and returned vehicle details.'
        : 'Vehicle lookup succeeded and returned vehicle details.'));
    } else if (lk.state === 'failed_provider_unavailable') {
      content.append(node('p', 'inspection-warn', 'The vehicle details provider was unavailable. The lookup was attempted but no registration details were retrieved.'));
    } else if (lk.state === 'no_result') {
      content.append(node('p', 'quiet-copy', 'The vehicle lookup was attempted but returned no result.'));
    } else {
      if (lookup.error_code && lookupMessages[lookup.error_code]) {
        content.append(node('p', 'quiet-copy', lookupMessages[lookup.error_code]));
      } else {
        content.append(node('p', 'quiet-copy', 'No supported registration number was found, so lookup was skipped.'));
      }
    }
    const recognized = Array.isArray(ocr.result) ? ocr.result.filter(item => item.status === 'completed' && item.text) : [];
    if (recognized.length) {
      recognized.forEach((entry, index) => {
        const evidence = node('p', 'evidence-copy');
        evidence.append(node('small', '', `TEXT FOUND IN PHOTO ${index + 1}`));
        evidence.append(document.createTextNode(entry.text));
        content.append(evidence);
      });
    } else {
      content.append(node('p', 'quiet-copy', 'No readable text was returned from the photos. Text recognition does not verify vehicle identity.'));
    }
  }

  function renderVehicleSpecs(workflow) {
    const content = $('vehicle-specs');
    if (!content) return;
    content.replaceChildren();
    const report = workflow.stages?.report?.result?.report_data || {};
    const lookupResult = report.vehicle_details_lookup || {};
    const lookup = lookupResult.details || {};
    const assessmentDetails = report.assessment?.vehicle_details || {};
    const estimates = Array.isArray(report.price_estimates) ? report.price_estimates : [];
    const estimateVehicle = estimates.at(-1)?.vehicle || {};
    const provenance = {
      ...(report.vehicle_details_provenance || {}),
      ...(lookupResult.field_provenance || {}),
      ...(estimates.at(-1)?.provenance || {}),
    };
    const specs = [
      { key: 'make', label: 'Make', source: lookup.make || estimateVehicle.make || assessmentDetails.make },
      { key: 'model', label: 'Model', source: lookup.model || estimateVehicle.model || assessmentDetails.model },
      { key: 'variant', label: 'Variant', source: lookup.variant || estimateVehicle.variant || assessmentDetails.variant },
      { key: 'registration_year', label: 'Year', source: lookup.registration_date ? String(lookup.registration_date).slice(0, 4) : (estimateVehicle.registration_year || assessmentDetails.registration_year || assessmentDetails.year) },
      { key: 'fuel_type', label: 'Fuel type', source: lookup.fuel_type || estimateVehicle.fuel_type || assessmentDetails.fuel_type },
      { key: 'engine_cc', label: 'Engine capacity · cc', source: lookup.engine_cc || estimateVehicle.engine_cc || assessmentDetails.engine_cc },
      { key: 'max_power_bhp', label: 'Maximum power · bhp', source: lookup.max_power_bhp || estimateVehicle.max_power_bhp || assessmentDetails.max_power_bhp },
      { key: 'transmission', label: 'Transmission', source: lookup.transmission || estimateVehicle.transmission || assessmentDetails.transmission },
      { key: 'seats', label: 'Seats', source: lookup.seats || estimateVehicle.seats || assessmentDetails.seats },
      { key: 'mileage_kmpl', label: 'Mileage · km/l', source: lookup.mileage_kmpl || estimateVehicle.mileage_kmpl || assessmentDetails.mileage_kmpl },
      { key: 'owner_count', label: 'Owner count', source: lookup.owner_count || estimateVehicle.owner_count || assessmentDetails.owner_count },
    ];
    const list = node('div', 'vehicle-specs-list');
    specs.forEach(spec => {
      if (spec.source === null || spec.source === undefined || spec.source === '') return;
      const item = node('div', 'vehicle-spec-item');
      const source = provenance[spec.key];
      const sourceLabel = source === 'vehicle_api' ? 'Vehicle API' : source === 'model_default' ? 'Model default' : source === 'generic_fallback' ? 'Generic fallback' : source === 'user_input' ? 'User provided — not independently verified' : 'Unknown';
      if (sourceLabel === 'Unknown') return;
      item.append(node('span', 'spec-label', spec.label), node('span', 'spec-value', String(spec.source)), node('span', 'spec-source', `(${sourceLabel})`));
      list.append(item);
    });
    if (!list.childElementCount) {
      content.append(node('p', 'quiet-copy', 'No sourced vehicle specifications are available.'));
      return;
    }
    content.append(list);
  }

  function renderCondition(workflow) {
    const content = $('condition-findings');
    if (!content) return;
    content.replaceChildren();
    const stage = workflow.stages?.damage_detection || {};
    const [status, tone] = cleanStatus(stage.status);
    setResultStatus('condition-status', status, tone);
    if (sampleReportActive) {
      content.append(node('p', 'quiet-copy', 'Synthetic demonstration: damage findings below are illustrative model outputs, not a live inference, and were not detected on the reference photographs shown.'));
    }
    const reportData = workflow.stages?.report?.result?.report_data || {};
    const condition = reportData.condition_assessment || {};
    if (condition.category) {
      content.append(node('p', 'condition-category', 'Condition evidence: ' + condition.category.replace(/_/g, ' ')));
    }
    const reportDamage = reportData.stages?.damage_detection || {};
    const imageResults = Array.isArray(reportDamage.image_results) ? reportDamage.image_results : [];
    const scans = Array.isArray(stage.result?.results) ? stage.result.results : [];
    const allFindings = [
      ...(Array.isArray(stage.result?.findings) ? stage.result.findings : []),
      ...(Array.isArray(reportData.damage_findings) ? reportData.damage_findings : []),
      ...scans.flatMap(scan => Array.isArray(scan.findings) ? scan.findings : []),
      ...imageResults.flatMap(scan => Array.isArray(scan.findings) ? scan.findings : []),
    ].filter((finding, index, values) => {
      const key = finding.id || [
        finding.image_id, finding.damage_type, finding.confidence,
        JSON.stringify(finding.bounding_box || null), finding.component, finding.description,
      ].join('|');
      return values.findIndex(candidate => {
        const candidateKey = candidate.id || [
          candidate.image_id, candidate.damage_type, candidate.confidence,
          JSON.stringify(candidate.bounding_box || null), candidate.component, candidate.description,
        ].join('|');
        return candidateKey === key;
      }) === index;
    });
    const imageRecords = Array.isArray(reportData.images) ? reportData.images : [];
    const orderedIds = [...new Set([
      ...imageRecords.map(image => image.id).filter(Boolean),
      ...imageIds.filter(Boolean),
      ...scans.map(scan => scan.image_id).filter(Boolean),
      ...imageResults.map(scan => scan.image_id).filter(Boolean),
    ])];
    let visibleIds = orderedIds;
    if (!sampleReportActive) {
      // Real assessment: Condition Review shows only photos tied to actual damage
      // findings. Normal photos and photos with no damage are not displayed here.
      const findingImageIds = new Set(allFindings.map(f => f.image_id).filter(Boolean));
      visibleIds = orderedIds.filter(id => findingImageIds.has(id));
      if (!visibleIds.length) {
        const emptyFindings = node('div', 'empty-findings');
        emptyFindings.append(node('span', '', '•'), node('p', 'quiet-copy', 'No damage was detected in the uploaded photos, so no damage findings are shown in Condition Review.'));
        content.append(emptyFindings);
        return;
      }
    }
    if (!visibleIds.length) {
      const emptyFindings = node('div', 'empty-findings');
      emptyFindings.append(node('span', '', '•'), node('p', 'quiet-copy', 'No uploaded image evidence is available for this review.'));
      content.append(emptyFindings);
      return;
    }

    const cardList = node('div', 'condition-image-list');
    const svgNamespace = 'http://www.w3.org/2000/svg';
    visibleIds.forEach((imageId, index) => {
      const metadata = imageRecords.find(image => image.id === imageId) || {};
      const scan = imageResults.find(item => item.image_id === imageId)
        || scans.find(item => item.image_id === imageId) || {};
      const findings = allFindings.filter(item => item.image_id === imageId);
      const outcome = scan.inspection_outcome || scan.status || metadata.inspection_outcome
        || metadata.damage_inspection_status || 'unavailable';
      const category = scan.image_type || metadata.image_type;
      const card = node('article', 'condition-image-card');
      card.dataset.imageId = imageId;
      const heading = node('div', 'condition-image-heading');
      heading.append(node('h4', '', metadata.original_filename || ('Submitted photo ' + (index + 1))));
      const status = node('span', 'condition-outcome', 'Inspection unavailable');
      const frame = node('div', 'condition-image-frame');
      const photo = document.createElement('img');
      photo.className = 'condition-photo';
      photo.alt = 'Original submitted vehicle photo ' + (index + 1);
      const photoIndex = imageIds.indexOf(imageId);
      const preview = photoIndex >= 0 ? previewUrls[photoIndex] : null;
      const metaSrc = metadata.src || metadata.preview_url || null;
      if (preview) photo.src = preview;
      else if (metaSrc) photo.src = metaSrc;
      else photo.dataset.imageId = imageId;
      const original = node('a', 'condition-original', 'Open original photo');
      original.dataset.imageId = imageId;
      original.target = '_blank';
      original.rel = 'noopener noreferrer';
      if (preview) original.href = preview;
      else if (metaSrc) original.href = metaSrc;
      const annotation = document.createElementNS(svgNamespace, 'svg');
      annotation.classList.add('damage-annotation-layer');
      annotation.setAttribute('aria-hidden', 'true');
      frame.append(photo, annotation);
      card.append(heading, status, frame, original);

      if (outcome === 'completed_with_findings' || scan.status === 'completed_with_findings') {
        status.textContent = findings.length ? 'Damage detected' : 'Findings recorded';
        status.dataset.tone = 'warn';
      } else if (outcome === 'completed_no_findings' || scan.status === 'completed_no_findings') {
        status.textContent = 'No visible damage detected';
        card.append(node('p', 'quiet-copy', 'This completed visual scan does not establish mechanical or hidden structural condition.'));
      } else if (outcome === 'inference_failed' || outcome === 'failed' || scan.status === 'failed') {
        status.textContent = 'Inspection failed';
        status.dataset.tone = 'warn';
        card.append(node('p', 'quiet-copy', 'Damage inspection failed. No conclusion about damage can be drawn from this image.'));
      } else if (outcome === 'inference_unavailable' || outcome === 'inspection_unavailable' || scan.status === 'unavailable') {
        status.textContent = 'Inspection unavailable';
        card.append(node('p', 'quiet-copy', scan.reason || 'Damage inspection could not be performed; this is not a no-damage result.'));
      } else if (outcome === 'classification_uncertain' || category === 'unknown') {
        status.textContent = 'Needs image review';
        card.append(node('p', 'quiet-copy', scan.reason || 'Image type could not be classified confidently. Review the image type before scanning.'));
      } else if (outcome === 'ineligible' || scan.damage_eligible === false || metadata.damage_eligible === false) {
        status.textContent = 'Not eligible for damage scan';
        card.append(node('p', 'quiet-copy', scan.reason || metadata.damage_rejection_reason || 'This image type was excluded from damage inspection.'));
      } else {
        status.textContent = 'Inspection unavailable';
        card.append(node('p', 'quiet-copy', 'No completed inspection result is recorded for this image.'));
      }

      findings.forEach(finding => {
        const row = node('div', 'condition-finding');
        row.append(node('strong', '', String(finding.damage_type || 'Visible finding').replace(/_/g, ' ')));
        if (finding.severity) row.append(node('span', 'finding-severity', String(finding.severity).replace(/_/g, ' ')));
        if (finding.repair_cost_inr != null && Number.isFinite(Number(finding.repair_cost_inr))) {
          row.append(node('span', 'finding-repair-cost', 'Estimated repair ' + money(finding.repair_cost_inr)));
        }
        const description = finding.description || (finding.component
          ? 'Part: ' + finding.component
          : 'Part or precise location was not identified by the model.');
        row.append(node('p', 'quiet-copy', description));
        const confidenceValue = Number(finding.confidence);
        if (finding.confidence !== null && finding.confidence !== undefined
          && Number.isFinite(confidenceValue) && confidenceValue >= 0 && confidenceValue <= 1) {
          row.append(node('span', 'confidence', (confidenceValue * 100).toFixed(1) + '% model confidence'));
        }
        card.append(row);

        const box = finding.bounding_box;
        if (!box || !['x1', 'y1', 'x2', 'y2'].every(key => Number.isFinite(Number(box[key])))) return;
        const addAnnotation = () => {
          if (!photo.naturalWidth || !photo.naturalHeight) return;
          let { x1, y1, x2, y2 } = Object.fromEntries(['x1', 'y1', 'x2', 'y2'].map(key => [key, Number(box[key])]));
          if ([x1, y1, x2, y2].every(value => value >= 0 && value <= 1)) {
            x1 *= photo.naturalWidth; x2 *= photo.naturalWidth;
            y1 *= photo.naturalHeight; y2 *= photo.naturalHeight;
          }
          if (x2 <= x1 || y2 <= y1) return;
          annotation.setAttribute('viewBox', '0 0 ' + photo.naturalWidth + ' ' + photo.naturalHeight);
          const rect = document.createElementNS(svgNamespace, 'rect');
          rect.setAttribute('x', String(x1)); rect.setAttribute('y', String(y1));
          rect.setAttribute('width', String(x2 - x1)); rect.setAttribute('height', String(y2 - y1));
          rect.classList.add('damage-box');
          rect.setAttribute('aria-label', String(finding.damage_type || 'Damage') + ' detected region');
          annotation.append(rect);
        };
        if (photo.complete) addAnnotation();
        else photo.addEventListener('load', addAnnotation, { once: true });
      });
      if (!findings.length && outcome === 'completed_with_findings') {
        card.append(node('p', 'quiet-copy', 'The scan reports findings, but per-finding details are unavailable in the saved report.'));
      }
      cardList.append(card);
    });
    content.append(cardList);
    const repairTotal = allFindings.reduce((sum, finding) => {
      const cost = Number(finding.repair_cost_inr);
      return sum + (Number.isFinite(cost) && cost > 0 ? cost : 0);
    }, 0);
    if (repairTotal > 0) {
      const breakdown = node('div', 'repair-breakdown');
      breakdown.append(node('h4', '', 'Estimated repair cost breakdown'));
      const rows = node('ul', 'repair-breakdown-list');
      allFindings.forEach(finding => {
        const cost = Number(finding.repair_cost_inr);
        if (!Number.isFinite(cost) || cost <= 0) return;
        const row = node('li', '');
        row.append(node('span', '', String(finding.damage_type || 'Visible finding').replace(/_/g, ' ')));
        row.append(node('span', 'repair-breakdown-cost', money(cost)));
        rows.append(row);
      });
      breakdown.append(rows);
      breakdown.append(node('div', 'repair-breakdown-total', 'Total estimated repairs · ' + money(repairTotal)));
      content.append(breakdown);
    } else if (!sampleReportActive && allFindings.length) {
      content.append(node('p', 'quiet-copy', 'Estimated repair costs are not available for these findings.'));
    }
    content.append(node('p', 'quiet-copy', 'Findings are model outputs, not a substitute for an in-person inspection.'));
  }
  function pricingNeedsFeatures(stage) {
    const unresolved = [
      ...(stage?.result?.missing_fields || []),
      ...(stage?.result?.invalid_fields || []),
    ];
    return ['odometer_km', 'seller_type', 'transmission', 'mileage_kmpl', 'max_power_bhp']
      .some(field => unresolved.includes(field));
  }

  function missingPricingLabels(stage) {
    const names = [
      ...(stage?.result?.missing_fields || []),
      ...(stage?.result?.invalid_fields || []),
    ];
    const labels = {
      odometer_km: 'odometer reading',
      seller_type: 'seller type',
      make: 'make',
      model: 'model',
      registration_year: 'registration year',
      fuel_type: 'fuel type',
      transmission: 'transmission',
      mileage_kmpl: 'mileage',
      engine_cc: 'engine capacity',
      max_power_bhp: 'maximum power',
      seats: 'seating capacity',
    };
    return names.map(name => labels[name] || name).filter(name => name in labels);
  }

  const pricingFieldDefinitions = {
    odometer_km: { label: 'Odometer · km', type: 'number', min: 0, max: 2000000, step: 1, placeholder: '' },
    seller_type: { label: 'Seller type', options: [['Individual', 'Individual'], ['Dealer', 'Dealer'], ['Trustmark Dealer', 'Trustmark Dealer']] },
    transmission: { label: 'Transmission type', options: [['manual', 'Manual'], ['automatic', 'Automatic'], ['amt', 'AMT'], ['cvt', 'CVT'], ['dct', 'DCT']] },
    mileage_kmpl: { label: 'Mileage · km/l', type: 'number', min: 0.1, max: 100, step: 'any', placeholder: '' },
    max_power_bhp: { label: 'Maximum power · bhp', type: 'number', min: 0.1, max: 2000, step: 'any', placeholder: '' },
  };

  const fuelMap = { Petrol: 'petrol', Diesel: 'diesel', CNG: 'cng', LPG: 'lpg', Electric: 'electric' };
  const transmissionMap = {
    Manual: 'manual', Automatic: 'automatic', AMT: 'amt', CVT: 'cvt', DCT: 'dct',
    manual: 'manual', automatic: 'automatic',
    amt: 'amt', cvt: 'cvt', dct: 'dct',
  };

  function reportVehiclePrefill() {
    const report = latestWorkflow?.stages?.report?.result?.report_data || {};
    const lookup = report.vehicle_details_lookup?.details || {};
    const assessmentDetails = report.assessment?.vehicle_details || {};
    const estimates = Array.isArray(report.price_estimates) ? report.price_estimates : [];
    const estimateVehicle = estimates.at(-1)?.vehicle || {};
    const sources = [assessmentDetails, lookup, estimateVehicle, pricingVehicle || {}];
    const aliases = {
    make: ['make'],
    model: ['model'],
    registration_year: ['registration_year', 'year', 'manufacturing_year'],
    odometer_km: ['odometer_km', 'mileage_km'],
    fuel_type: ['fuel_type'],
    transmission: ['transmission'],
    seller_type: ['seller_type'],
    mileage_kmpl: ['mileage_kmpl'],
    engine_cc: ['engine_cc'],
    max_power_bhp: ['max_power_bhp'],
    seats: ['seats'],
    owner_count: ['owner_count'],
  };
  const values = {};
  for (const source of sources) {
    if (source && source.registration_date && !source.registration_year) {
      const parsedDate = new Date(source.registration_date);
      if (!Number.isNaN(parsedDate.getTime())) source.registration_year = parsedDate.getFullYear();
    }
  }
    for (const [field, keys] of Object.entries(aliases)) {
      for (const source of sources) {
        const key = keys.find(candidate => source[candidate] !== null && source[candidate] !== undefined && source[candidate] !== '');
        if (key) {
          let value = source[key];
          if (field === 'fuel_type') value = fuelMap[value] || value;
          if (field === 'transmission') value = transmissionMap[value] || value;
          values[field] = value;
          break;
        }
      }
    }
    return values;
  }

  function renderPricingFields(missingFields, prefill = reportVehiclePrefill()) {
    const fields = $('pricing-fields');
    fields.replaceChildren();
    for (const name of missingFields) {
      const definition = pricingFieldDefinitions[name];
      if (!definition || definition.readOnly) continue;
      const label = node('label', 'field');
      label.append(node('span', '', definition.label));
      let control;
      if (definition.options) {
        control = document.createElement('select');
        const placeholder = node('option', '', 'Select');
        placeholder.value = '';
        control.append(placeholder);
        for (const [value, text] of definition.options) {
          const option = node('option', '', text);
          option.value = value;
          control.append(option);
        }
      } else {
        control = document.createElement('input');
        control.type = definition.type;
        if (definition.maxLength) control.maxLength = definition.maxLength;
        if (definition.min !== undefined) control.min = String(definition.min);
        if (definition.max !== undefined) control.max = String(definition.max);
        if (definition.step !== undefined) control.step = String(definition.step);
        control.placeholder = definition.placeholder || '';
      }
      control.name = name;
      control.required = true;
      control.value = prefill[name] === undefined ? '' : String(prefill[name]);
      control.dataset.originalValue = control.value;
      if (name === 'max_power_bhp') label.append(node('small', 'field-help', 'Refer to official vehicle documents or manufacturer specifications rather than guess.'));
      if (['transmission', 'mileage_kmpl', 'max_power_bhp'].includes(name)) {
        label.append(node('small', 'field-help', 'Prefilled from available vehicle data. Change only to correct the value.'));
      }
      label.append(control);
      fields.append(label);
    }
  }

  function renderPrice(workflow) {
    const content = $('price-content');
    const prompt = $('pricing-details-prompt');
    if (!content || !prompt) return;
    content.replaceChildren();
    prompt.hidden = true;
    const stage = workflow.stages?.pricing || {};
    const report = workflow.stages?.report?.result?.report_data;
    const decision = report?.pricing_decision || {};
    let priceStatus = 'Inspection unavailable';
    let priceTone = 'muted';
    if (decision.pricing_eligible === true && stage.status === 'available') {
      priceStatus = decision.condition_adjustment_inr ? 'Valuation adjusted' : 'Valuation available';
      priceTone = '';
    } else if (decision.pricing_eligible === false) {
      priceStatus = ['inspection_unavailable', 'inspection_failed'].includes(decision.condition_category)
        ? 'Inspection unavailable'
        : 'Valuation withheld';
      priceTone = 'warn';
    }
    setResultStatus('price-status', priceStatus, priceTone);
    const prediction = stage.result;
    if (decision.pricing_eligible !== true) {
      const preliminaryBase = Number(decision.preliminary_base_estimate_inr != null
        ? decision.preliminary_base_estimate_inr
        : decision.audit?.base_ml_estimate_inr);
      const hasPreliminaryBase = Number.isFinite(preliminaryBase) && preliminaryBase > 0;
      if (hasPreliminaryBase) {
        const prelim = node('div', 'price-highlight');
        prelim.append(node('small', '', 'PRELIMINARY AI MODEL PREDICTION · INR'));
        prelim.append(node('strong', '', money(preliminaryBase)));
        prelim.append(node('p', '', 'Unadjusted research-model estimate before damage or repair-cost adjustment. Not verified market value.'));
        content.append(prelim);
      }
      // Surface the canonical buyer-facing indicative estimate (the same value
      // used by Price Perspective / Valuation Comparison) prominently when its
      // inputs support it. It is clearly labelled preliminary/indicative and
      // never presented as a verified condition-adjusted valuation.
      const canonicalEstimate = Number(report?.price_perspective?.buyer_facing_estimate_inr);
      if (Number.isFinite(canonicalEstimate) && canonicalEstimate > 0) {
        const ic = node('div', 'price-highlight');
        ic.append(node('small', '', 'INDICATIVE BUYER-FACING ESTIMATE · INR'));
        ic.append(node('strong', '', money(canonicalEstimate)));
        ic.append(node('p', '', 'Preliminary, indicative estimate computed from the asking price and repair-adjusted model estimate. Not a verified market value or professional appraisal.'));
        content.append(ic);
      }
      content.append(node('p', 'valuation-withheld', decision.withholding_message || 'A reliable condition-adjusted resale estimate is unavailable.'));
      if (decision.condition_category) content.append(node('p', 'quiet-copy', `Condition status: ${String(decision.condition_category).replace(/_/g, ' ')}. Condition-adjusted valuation is withheld.`));
      if (decision.human_review_required) content.append(node('p', 'quiet-copy', 'A qualified in-person inspection is recommended before relying on a resale valuation.'));
    } else if (prediction && stage.status === 'available') {
      const highlight = node('div', 'price-highlight');
      highlight.append(node('small', '', 'RESEARCH MODEL ESTIMATE · INR'));
      highlight.append(node('strong', '', money(prediction.amount)));
      highlight.append(node('p', '', prediction.model_name || 'Research-only model'));
      content.append(highlight);
    } else {
      content.append(node('p', 'quiet-copy', pricingNeedsFeatures(stage)
        ? `A price estimate can be prepared after you provide or correct: ${missingPricingLabels(stage).join(', ')}.`
        : 'No model estimate is available. Check the required vehicle specifications and provide corrections where needed.'));
      const missing = missingPricingLabels(stage);
      if (missing.length) content.append(node('p', 'quiet-copy', `Still needed: ${missing.join(', ')}.`));
    }
    const estimates = report?.price_estimates || [];
    const inputSources = estimates.at(-1)?.provenance || stage.result?.provenance || stage.result?.input_provenance || {};
    const sourceEntries = Object.entries(inputSources);
    if (sourceEntries.length) {
      const sourceLabels = sourceEntries.map(([field, source]) => `${field}: ${source}`);
      content.append(node('p', 'quiet-copy', `Pricing input sources: ${sourceLabels.join('; ')}.`));
    }

    const recommendation = report?.buyer_recommendation || {};
    const sellerAsking = recommendation.asking_price_inr;
    if (sellerAsking) {
      const asking = node('div', 'asking-row');
      asking.append(node('span', '', "Seller's asking price"), node('strong', '', money(sellerAsking)));
      content.append(asking);
      content.append(node('p', 'quiet-copy', 'Seller asking price source: user_input.'));
    }
    if (recommendation.absolute_difference_inr !== null && recommendation.absolute_difference_inr !== undefined) {
      const difference = node('div', 'price-difference');
      const percentage = recommendation.difference_percent_of_ml_estimate;
      const percentageNumber = Number(percentage);
      const percentageLabel = percentage !== null && percentage !== undefined && Number.isFinite(percentageNumber)
        ? ` · ${percentageNumber.toFixed(2)}%`
        : '';
      difference.append(
        node('span', '', 'Difference from model estimate'),
        node('strong', '', `${money(recommendation.absolute_difference_inr)}${percentageLabel}`),
      );
      content.append(difference);
      content.append(node(
        'p',
        'price-disclaimer',
        'This comparison is indicative and does not guarantee the final negotiated price.',
      ));
    }
    content.append(node(
      'p',
      'price-disclaimer',
      'Figures are estimates and may differ from actual outcomes. The model estimate is not verified market value or a guaranteed sale price.',
    ));
    $('pricing-form').hidden = true;
    $('edit-pricing-details').hidden = false;
    $('pricing-fields').replaceChildren();
    setMessage($('pricing-message'), '');
    prompt.hidden = false;
  }

  function renderLLMNarrative(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const narrative = report.llm_narrative || report.llmNarrative;
    const container = $('report-shell');
    if (!container) return;
    container.querySelector('section.llm-narrative')?.remove();
    if (!narrative) {
      // Real draft reports may have no narrative (LLM disabled / provider
      // unavailable). Show an explicit, safe unavailable state instead of
      // silence, and surface the recorded provider/generation status.
      const gen = report.llm_generation || {};
      let why = 'The AI narrative provider returned no validated output.';
      if (gen.status === 'unavailable') {
        if (gen.reason === 'llm_disabled_or_not_configured') {
          why = 'AI narrative generation is disabled or the provider is not configured.';
        } else if (gen.reason) {
          why = `AI narrative generation was unavailable (${String(gen.reason).replace(/_/g, ' ')}).`;
        } else {
          why = 'The AI narrative provider was unavailable or returned no validated output.';
        }
      } else if (gen.status === 'reused' || gen.status === 'generated') {
        why = 'An AI-generated narrative is not attached to this report snapshot.';
      }
      const section = node('section', 'report-section llm-narrative narrative-unavailable');
      section.dataset.tone = 'warn';
      section.append(node('h3', '', 'AI-generated inspection narrative'));
      section.append(node('p', 'narrative-unavailable-note', why + ' The remaining report sections reflect verified system data.'));
      const footnote = container.querySelector('.report-footnote');
      if (footnote) footnote.insertAdjacentElement('beforebegin', section);
      else container.append(section);
      return;
    }
    const section = node('section', 'report-section llm-narrative');
    section.append(node('h3', '', 'AI-generated inspection narrative'));
    section.append(node('p', 'quiet-copy', 'AI-generated explanation based only on the structured assessment evidence. This is not a professional mechanical inspection.'));
    const labels = {
      vehicle_overview: 'Vehicle overview',
      overall_condition_summary: 'Overall condition',
      detected_damage_explanation: 'Detected damage',
      potential_inspection_risks: 'Potential risks',
      buyer_recommendations: 'Buyer recommendations',
      price_estimate_explanation: 'Price estimate',
      missing_information_and_limitations: 'Limitations',
      vehicle_identity_and_lookup_summary: 'Vehicle identity and lookup evidence',
      market_valuation_explanation: 'Market research',
    };
    Object.entries(labels).forEach(([key, label]) => {
      if (!narrative[key]) return;
      const block = node('div', 'narrative-block');
      block.append(node('h4', '', label));
      String(narrative[key]).split(/\n+/).forEach(line => {
        const trimmed = line.trim();
        if (!trimmed) return;
        if (/^[-*]\s+/.test(trimmed)) {
          const item = node('li', '', trimmed.replace(/^[-*]\s+/, ''));
          let list = block.querySelector('ul.narrative-list');
          if (!list) {
            list = node('ul', 'narrative-list');
            block.append(list);
          }
          list.append(item);
        } else {
          block.append(node('p', '', trimmed));
        }
      });
      section.append(block);
    });
    // Place the narrative immediately before the report footnote (the last
    // element before the footer), matching the unavailable-path placement.
    const footnote = container.querySelector('.report-footnote');
    if (footnote) footnote.insertAdjacentElement('beforebegin', section);
    else container.append(section);
  }


  function recommendationStatusLabel(status) {
    const rec = String(status || '').trim().toLowerCase();
    if (rec === 'negotiate') return { label: 'NEGOTIATE', tone: '' };
    if (rec === 'buy') return { label: 'BUY', tone: '' };
    if (rec === 'avoid') return { label: 'AVOID', tone: 'warn' };
    if (rec === 'insufficient_evidence' || rec === 'insufficient evidence') return { label: 'INSUFFICIENT EVIDENCE', tone: 'warn' };
    if (rec === 'further_inspection' || rec === 'further inspection') return { label: 'INSPECTION REQUIRED', tone: 'warn' };
    return null;
  }

  function renderRecommendation(workflow) {
    const content = $('recommendation-content');
    if (!content) return;
    content.replaceChildren();
    const reportStage = workflow.stages?.report;
    const report = reportStage?.result?.report_data;
    const recommendation = report?.buyer_recommendation;
    // Status badge should reflect the recommendation, not raw pipeline availability.
    // This avoids a misleading 'Ready' label when further inspection is required.
    let status;
    let tone = '';
    if (recommendation?.status) {
      const mapped = recommendationStatusLabel(recommendation.status);
      if (mapped) { status = mapped.label; tone = mapped.tone; }
      else { const [s, t] = cleanStatus(reportStage?.status); status = s; tone = t; }
    } else {
      const [s, t] = cleanStatus(reportStage?.status);
      status = s;
      tone = t;
    }
    if (reportStage) setResultStatus('report-status', status, tone);
    if (!recommendation) {
      content.append(node('p', 'quiet-copy', 'The summary could not be prepared. The results above reflect only completed checks.'));
      return;
    }
    const box = node('div', 'recommendation-box');
    box.dataset.kind = recommendation.status || 'insufficient_evidence';
    const riskLabel = String(recommendation.risk_level || '').replace(/_/g, ' ').trim();
    if (riskLabel) {
      box.append(node('span', 'recommendation-risk', riskLabel + ' risk'));
    }
    box.append(node('h4', '', (recommendation.status || 'insufficient_evidence').replace(/_/g, ' ')));
    box.append(node('p', '', recommendation.explanation || 'No recommendation explanation was returned.'));
    if (Array.isArray(recommendation.next_steps) && recommendation.next_steps.length) {
      const list = node('ul', '');
      recommendation.next_steps.forEach(step => list.append(node('li', '', step)));
      box.append(list);
    }
    content.append(box);
  }

  function renderMarket(workflow) {
    const overview = $('report-overview');
    overview.replaceChildren();
    const reportStage = workflow.stages?.report;
    const report = reportStage?.result?.report_data;
    $('sample-report-banner').hidden = !sampleReportActive;
    const market = report?.market_valuation || {};
    let marketListings = Array.isArray(market.market_research_results)
      ? market.market_research_results.filter(listing =>
        listing
        && listing.priced_used_listing !== false
        && listing.priced_comparable !== false
      )
      : Array.isArray(market.comparables)
        ? market.comparables.map(listing => ({
          source_url: listing.source_url,
          asking_price_inr: listing.advertised_price_inr,
          variant: listing.variant,
          year: listing.year,
        }))
        : [];
    marketListings.sort((left, right) => {
      const target = report?.assessment?.vehicle_details || {};
      const targetYear = target.registration_year || target.year || target.manufacturing_year;
      const leftExact = Number(Boolean(target.variant && String(left.variant || '').toLowerCase() === String(target.variant).toLowerCase()))
        + Number(Boolean(targetYear && Number(left.year) === Number(targetYear)));
      const rightExact = Number(Boolean(target.variant && String(right.variant || '').toLowerCase() === String(target.variant).toLowerCase()))
        + Number(Boolean(targetYear && Number(right.year) === Number(targetYear)));
      return rightExact - leftExact;
    });
    const recommendation = report?.buyer_recommendation || {};
    const decision = report?.pricing_decision || {};
    const estimate = decision.pricing_eligible === true
      ? (decision.customer_facing_estimate_inr || recommendation.ml_estimate_inr)
      : null;
    const pp = report?.price_perspective || {};
    const canonicalEstimate = pp.buyer_facing_estimate_inr != null
      ? pp.buyer_facing_estimate_inr
      : null;
    // One canonical buyer-facing estimate across all report sections: prefer the
    // midpoint computed by the price-perspective builder, falling back to the
    // condition-adjusted research estimate when the midpoint is unavailable.
    const heroEstimate = canonicalEstimate != null ? canonicalEstimate : estimate;
    // Price-spread comparability gate: only show listings whose asking price is
    // within ₹1,00,000 of the subject vehicle's reference price. The subject's
    // asking price is the primary reference; when unavailable, fall back to the
    // indicative buyer-facing / condition-adjusted estimate.
    const MAX_LISTING_PRICE_SPREAD = 100000;
    const referencePrimary = Number(recommendation.asking_price_inr) || Number(report?.assessment?.asking_price_inr) || 0;
    const referenceFallback = Number(canonicalEstimate) || Number(estimate) || Number(recommendation.ml_estimate_inr) || 0;
    const listingReferencePrice = referencePrimary || referenceFallback;
    const priceFilterApplied = listingReferencePrice > 0;
    if (priceFilterApplied) {
      marketListings = marketListings.filter(listing => {
        const asking = Number(listing.asking_price_inr != null ? listing.asking_price_inr : listing.advertised_price_inr);
        return Number.isFinite(asking) && Math.abs(asking - listingReferencePrice) <= MAX_LISTING_PRICE_SPREAD;
      });
    }
    const heroRange = Array.isArray(pp.final_indicative_range_inr) && pp.final_indicative_range_inr.length === 2
      ? `${money(pp.final_indicative_range_inr[0])} – ${money(pp.final_indicative_range_inr[1])}`
      : resalePriceRange(heroEstimate);
    // One canonical headline: when a computed indicative estimate exists (even if
    // condition-adjusted valuation is withheld) it is shown, explicitly labelled
    // preliminary/indicative rather than as an established valuation.
    const headlineLabel = heroEstimate != null
      ? 'INDICATIVE ESTIMATED RESALE PRICE'
      : (decision.pricing_eligible === true ? 'ESTIMATED RESALE PRICE' : 'RESALE VALUATION WITHHELD');
    const estimateTile = node('section', 'report-price-hero');
    estimateTile.setAttribute('aria-label', 'Estimated resale price');
    estimateTile.append(node('p', 'report-price-label', headlineLabel));
    estimateTile.append(node(
      'strong',
      'report-price-range',
      heroEstimate != null ? money(heroEstimate) : (heroRange || 'Not available'),
    ));
    estimateTile.append(node(
      'p',
      'report-price-method',
      heroEstimate != null
        ? (pp.buyer_facing_estimate_label || 'Indicative buyer-facing estimate; preliminary and not a verified market value.')
        : (decision.pricing_eligible !== true
          ? (decision.withholding_message || 'A condition-adjusted resale estimate is not available.')
          : 'Rounded to the nearest ₹10,000 band from the research model estimate; not a confidence interval.'),
    ));
    estimateTile.append(node(
      'p',
      'report-price-disclaimer',
      'Actual selling price may vary depending on vehicle condition, location, ownership and market demand.',
    ));
    overview.append(estimateTile);

    const shell = $('report-shell');
    const submittedRegistration = document.getElementById('registration-number').value.trim();
    const reportData = report || {};
    const registration = submittedRegistration || reportData.assessment?.registration_number;
    $('report-subtitle').textContent = sampleReportActive
      ? 'Synthetic demonstration: fictional vehicle, photos, findings, and prices. No live data queried.'
      : registration
      ? `Registration reference: ${registration}. Check all details against the original documents.`
      : `${imageIds.length} photo${imageIds.length === 1 ? '' : 's'} reviewed. Vehicle identity details were not provided.`;
    renderVehicle(workflow, submittedRegistration);
    renderVehicleSpecs(workflow);
    renderCondition(workflow);
    renderPrice(workflow);
    renderRecommendation(workflow);
    renderLLMNarrative(workflow);

    const marketRegion = document.createElement('section');
    marketRegion.className = 'market-unavailable';
    const marketCopy = node('div', '');
    const listingPrices = marketListings.map(listing => Number(listing.asking_price_inr || listing.advertised_price_inr)).filter(Number.isFinite);
    if (listingPrices.length) {
      const chart = node('div', 'market-chart');
      chart.append(node('h4', '', 'Market comparison · synthetic listings'));
      const cap = Math.max(...listingPrices, Number(estimate) || 0, Number(recommendation.asking_price_inr) || 0);
      const bar = (label, value, tone) => {
        if (value == null || !Number.isFinite(Number(value)) || Number(value) <= 0) return;
        const row = node('div', 'market-chart-row');
        const barTrack = node('div', 'market-chart-track');
        const fill = node('div', `market-chart-fill ${tone || ''}`);
        fill.style.width = Math.round((Number(value) / cap) * 100) + '%';
        barTrack.append(fill);
        row.append(node('span', 'market-chart-label', label), barTrack, node('span', 'market-chart-value', money(value)));
        chart.append(row);
      };
      let minListing = Math.min(...listingPrices);
      let maxListing = Math.max(...listingPrices);
      bar('Lowest listing', minListing, '');
      bar('Highest listing', maxListing, '');
      bar('Condition-adjusted estimate', estimate, 'accent');
      bar("Seller's asking", recommendation.asking_price_inr, 'warn');
      marketCopy.append(chart);
    }
    const listingList = node('ul', 'market-listings');
    marketListings.forEach(listing => {
      const label = marketPriceLabel(
        listing.asking_price_inr || listing.advertised_price_inr
      );
      const sourceLink = marketSourceLink(listing.source_url);
      if (!label || !sourceLink) return;
      const entry = node('li', 'market-listing');
      entry.append(node('span', 'market-listing-price', label));
      const variant = typeof listing.variant === 'string' && listing.variant.trim()
        ? listing.variant.trim()
        : 'unavailable';
      const year = Number.isInteger(listing.year) ? String(listing.year) : 'unavailable';
      entry.append(node('small', '', `Variant: ${variant} · Year: ${year}`));
      entry.append(node('span', '', ' — '), sourceLink);
      listingList.append(entry);
    });
    if (listingList.childElementCount) {
      marketCopy.append(listingList);
    } else if (priceFilterApplied) {
      marketCopy.append(node('p', '', 'No comparable listings were within ₹1,00,000 of the subject vehicle\'s reference price, so none are shown.'));
    } else {
      marketCopy.append(node('p', '', 'No sourced used-car listings found.'));
    }
    marketRegion.append(marketCopy);
    // The market region lives in a persistent container that is never removed by
    // the real composer nor wiped by the extras-shell replaceChildren(), so it
    // survives report re-renders and does not depend on a .valuation-card that
    // the real render path removes.
    const marketBox = persistentChild('report-market-region');
    marketBox.replaceChildren();
    marketBox.append(marketRegion);
    shell.hidden = false;
  }

  function workflowFromReport(reportResponse) {
    const data = reportResponse?.report_data || {};
    const sourceStages = data.stages || {};
    const sourceDamage = sourceStages.damage_detection || {};
    const sourceDamageStatus = sourceDamage.status || 'unavailable';
    const reportFindings = Array.isArray(data.damage_findings) ? data.damage_findings : [];
    const legacyDamageStatus = sourceDamageStatus === 'results_available'
      ? (reportFindings.length ? 'completed_with_findings' : 'unavailable')
      : sourceDamageStatus === 'completed_no_findings'
        ? 'completed_no_findings'
        : sourceDamageStatus === 'failed'
          ? 'failed'
          : sourceDamageStatus === 'completed_with_findings'
            ? (reportFindings.length ? 'completed_with_findings' : 'unavailable')
            : 'unavailable';
    const latestEstimate = Array.isArray(data.price_estimates) ? data.price_estimates.at(-1) : null;
    const pricingDecision = data.pricing_decision || {};
    const savedPricing = sourceStages.pricing || {};
    const missingFields = Array.isArray(savedPricing.missing_fields) ? savedPricing.missing_fields : [];
    const savedPricingStatus = savedPricing.status;
    const pricingStatus = savedPricingStatus === 'available'
      ? (latestEstimate ? 'available' : 'unavailable')
      : savedPricingStatus === 'failed' ? 'failed'
        : savedPricingStatus === 'skipped' || savedPricingStatus === 'unavailable' ? 'unavailable'
          : latestEstimate ? 'available' : 'unavailable';
    const pricingErrorCode = savedPricing.error_code || (
      savedPricingStatus === 'skipped' ? 'missing_vehicle_attributes' : null
    );
    const stages = {
      ocr: { status: sourceStages.ocr?.status || 'unavailable', result: data.ocr_results || [] },
      damage_detection: {
        status: legacyDamageStatus,
        result: { ...sourceDamage, findings: reportFindings },
      },
      pricing: {
        status: pricingStatus,
        result: pricingStatus === 'available'
          ? { amount: pricingDecision.pricing_eligible === true ? (pricingDecision.customer_facing_estimate_inr || latestEstimate.amount) : null, model_name: latestEstimate.model_name }
          : { missing_fields: missingFields },
        errors: pricingErrorCode ? [{ code: pricingErrorCode }] : [],
      },
      report: { status: 'available', result: reportResponse },
    };
    const stageStatuses = [stages.ocr.status, stages.damage_detection.status, stages.pricing.status];
    const isComplete = value => value === 'available'
      || value === 'completed_with_findings'
      || value === 'completed_no_findings';
    const availableCount = stageStatuses.filter(isComplete).length;
    const allAvailable = stageStatuses.every(isComplete);
    return {
      assessment_id: reportResponse.assessment_id,
      status: allAvailable ? 'completed' : availableCount ? 'partial' : 'failed',
      stages,
    };
  }

  function svgDataUri(markup) {
    return 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(markup);
  }

  function sampleCarSvg(kind) {
    const paper = '<rect width="360" height="220" fill="#0e1520"/>';
    let svg = '';
    if (kind === 'front' || kind === 'bumper-damage') {
      svg = paper +
        '<path d="M92 176 L118 58 L242 58 L268 176 Z" fill="#dce3e7" stroke="#2f363c" stroke-width="3"/>' +
        '<rect x="126" y="72" width="48" height="28" rx="14" fill="#a7c6dd"/>' +
        '<rect x="186" y="72" width="48" height="28" rx="14" fill="#a7c6dd"/>' +
        '<rect x="118" y="56" width="124" height="10" fill="#2f363c"/>' +
        '<rect x="144" y="118" width="72" height="32" rx="4" fill="#eef3f5" stroke="#2f363c"/>' +
        '<rect x="120" y="174" width="120" height="26" rx="6" fill="#b9c5cc" stroke="#2f363c"/>' +
        '<circle cx="140" cy="198" r="14" fill="#20252a"/><circle cx="220" cy="198" r="14" fill="#20252a"/>' +
        '<text x="180" y="140" font-size="11" fill="#2f363c" text-anchor="middle">DEMO</text>';
      if (kind === 'bumper-damage') {
        svg += '<ellipse cx="180" cy="186" rx="26" ry="12" fill="rgba(216,75,55,0.35)" stroke="#d84b37" stroke-width="3"/>' +
          '<path d="M164 182 l-8 -6 M168 190 l-10 -4 M192 182 l8 -6" stroke="#d84b37" stroke-width="3" stroke-linecap="round"/>';
      }
    } else if (kind === 'rear' || kind === 'rear-scratch') {
      svg = paper +
        '<path d="M94 176 L112 62 L248 62 L266 176 Z" fill="#dce3e7" stroke="#2f363c" stroke-width="3"/>' +
        '<rect x="132" y="76" width="40" height="30" rx="8" fill="#e04f45"/>' +
        '<rect x="188" y="76" width="40" height="30" rx="8" fill="#e04f45"/>' +
        '<rect x="146" y="120" width="68" height="34" rx="4" fill="#eef3f5" stroke="#2f363c"/>' +
        '<rect x="122" y="174" width="116" height="26" rx="6" fill="#b9c5cc" stroke="#2f363c"/>' +
        '<circle cx="140" cy="198" r="14" fill="#20252a"/><circle cx="220" cy="198" r="14" fill="#20252a"/>' +
        '<text x="180" y="142" font-size="11" fill="#2f363c" text-anchor="middle">DEMO</text>';
      if (kind === 'rear-scratch') {
        svg += '<path d="M196 108 l30 -18 M192 118 l36 -22 M214 130 l26 -16" stroke="#d84b37" stroke-width="4" stroke-linecap="round" opacity="0.85"/>';
      }
    } else if (kind === 'left' || kind === 'right' || kind === 'door-dent') {
      svg = paper +
        '<path d="M66 150 L66 74 L116 58 L236 54 L312 68 L328 90 L328 150 Z" fill="#dce3e7" stroke="#2f363c" stroke-width="3"/>' +
        '<rect x="138" y="64" width="70" height="36" rx="9" fill="#a7c6dd"/>' +
        '<rect x="228" y="66" width="62" height="34" rx="9" fill="#a7c6dd"/>' +
        '<path d="M82 82 L114 74 L132 98 L82 98 Z" fill="#c4cdd3" stroke="#2f363c"/>' +
        '<circle cx="126" cy="158" r="18" fill="#20252a"/><circle cx="286" cy="158" r="18" fill="#20252a"/>' +
        '<path d="M126 150 L286 150" stroke="#2f363c" stroke-width="12"/>';
      if (kind === 'door-dent') {
        svg += '<ellipse cx="180" cy="104" rx="20" ry="13" fill="rgba(216,75,55,0.3)" stroke="#d84b37" stroke-width="3"/>';
      }
    } else if (kind === 'interior') {
      svg = paper +
        '<path d="M44 176 Q86 62 180 62 Q274 62 316 176 Z" fill="#39424a"/>' +
        '<rect x="66" y="96" width="228" height="42" rx="14" fill="#222a30" stroke="#4a555e"/>' +
        '<circle cx="180" cy="72" r="28" fill="none" stroke="#14191e" stroke-width="11"/>' +
        '<circle cx="180" cy="72" r="15" fill="#14191e"/>' +
        '<path d="M118 146 v44 h60 v-44 Z" fill="#2c343b"/>' +
        '<path d="M182 146 v44 h60 v-44 Z" fill="#2c343b"/>' +
        '<rect x="70" y="112" width="46" height="14" rx="4" fill="#4a555e"/>' +
        '<rect x="244" y="112" width="46" height="14" rx="4" fill="#4a555e"/>';
    }
    return svgDataUri('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 220">' + svg + '</svg>');
  }

  function illustrativeSampleReport() {
    const vehicle = {
      make: 'Maruti Suzuki', model: 'Swift', variant: 'VXi', registration_year: 2021,
      odometer_km: 42000, fuel_type: 'petrol', transmission: 'manual', seller_type: 'Individual',
      mileage_kmpl: 21.5, engine_cc: 1197, max_power_bhp: 88.5, seats: 5, owner_count: 1,
      colour: 'Pearl White', registration_date: '2021-06-15',
      insurance_expiry: '2024-06-14', puc_valid_until: '2024-05-30',
    };
    const mkFinding = (id, imageId, damageType, component, severity, confidence, description, cost, box) => ({
      id, image_id: imageId, damage_type: damageType, component, severity, confidence, description,
      repair_cost_inr: cost, bounding_box: box,
    });
    const frontFinding = mkFinding('sf-front', 'demo-bumper-damage', 'bumper_dent', 'front bumper', 'moderate', 0.91,
      'Visible dent on the lower front bumper with paint cracking; consistent with a low-speed impact.', 18500, null);
    const doorFinding = mkFinding('sf-door', 'demo-door-dent', 'door_dent', 'left front door', 'mild', 0.87,
      'Small crease dent near the front door sill with light surface scratching.', 12000, null);
    const rearFinding = mkFinding('sf-rear', 'demo-rear-scratch', 'scratch', 'rear bumper', 'minor', 0.84,
      'Several shallow scratches and scuffs along the rear bumper corner.', 4200, null);
    const damageFindings = [frontFinding, doorFinding, rearFinding];
    const cleanScan = (imageId, imageType) => ({
      image_id: imageId, status: 'completed_no_findings', image_type: imageType,
      inspection_outcome: 'completed_no_findings', findings: [],
    });
    const damageImageResults = [
      { image_id: 'demo-bumper-damage', status: 'completed_with_findings', image_type: 'damage', inspection_outcome: 'completed_with_findings', findings: [frontFinding] },
      { image_id: 'demo-door-dent', status: 'completed_with_findings', image_type: 'damage', inspection_outcome: 'completed_with_findings', findings: [doorFinding] },
      cleanScan('demo-front', 'exterior_front'),
      cleanScan('demo-left', 'exterior_side'),
      cleanScan('demo-right', 'exterior_side'),
      cleanScan('demo-interior', 'interior'),
    ];
    const imageRecords = [
      { id: 'demo-front', original_filename: 'front-exterior.jpg', image_type: 'exterior_front', src: './assets/demo/front-exterior.jpg', reference: true },
      { id: 'demo-left', original_filename: 'left-side.avif', image_type: 'exterior_side', src: './assets/demo/left-side.avif', reference: true },
      { id: 'demo-right', original_filename: 'right-side.jpg', image_type: 'exterior_side', src: './assets/demo/right-side.jpg', reference: true },
      { id: 'demo-interior', original_filename: 'dashboard-interior.avif', image_type: 'interior', src: './assets/demo/dashboard-interior.avif', reference: true },
      { id: 'demo-bumper-damage', original_filename: 'front-bumper-damage.jpg', image_type: 'damage', src: './assets/demo/front-bumper-damage.jpg', reference: true },
      { id: 'demo-door-dent', original_filename: 'door-dent.jpg', image_type: 'damage', src: './assets/demo/door-dent.jpg', reference: true },
    ];
    const lookupDetails = {
      registration_number: 'DEMO-RJ14-SWIFT-VXI-2021',
      make: 'Maruti Suzuki', model: 'Swift', variant: 'VXi', manufacturing_year: 2021,
      fuel_type: 'petrol', transmission: 'manual', vehicle_class: 'Hatchback',
      rto: 'Jaipur (RJ14)', colour: 'Pearl White', registration_date: '2021-06-15',
      engine_cc: 1197, max_power_bhp: 88.5, seats: 5, mileage_kmpl: 21.5, owner_count: 1,
    };
    const vehicleProvenance = {
      make: 'vehicle_api', model: 'vehicle_api', variant: 'vehicle_api', registration_year: 'vehicle_api',
      fuel_type: 'vehicle_api', engine_cc: 'vehicle_api', max_power_bhp: 'vehicle_api',
      transmission: 'vehicle_api', seats: 'vehicle_api', mileage_kmpl: 'vehicle_api', owner_count: 'vehicle_api',
    };
    const marketListings = [
      { source_url: 'https://example.com/listings/swift-vxi-2021-alpha', asking_price_inr: 545000, year: 2021, variant: 'VXi' },
      { source_url: 'https://example.com/listings/swift-vxi-2021-beta', asking_price_inr: 532000, year: 2021, variant: 'VXi' },
      { source_url: 'https://example.com/listings/swift-lxi-2021-gamma', asking_price_inr: 505000, year: 2021, variant: 'LXi' },
      { source_url: 'https://example.com/listings/swift-vxi-2020-delta', asking_price_inr: 485000, year: 2020, variant: 'VXi' },
    ];
    const estimateAmount = '485300.00';
    return {
      id: 'illustrative-sample',
      assessment_id: 'illustrative-sample',
      status: 'completed',
      summary: 'Synthetic demonstration case study of a 2021 Maruti Suzuki Swift VXi; not a real inspection.',
      generated_at: '2024-06-01T10:00:00Z',
      report_data: {
        assessment: {
          id: 'illustrative-sample', status: 'completed',
          registration_number: 'DEMO-RJ14-SWIFT-VXI-2021',
          vehicle_details: vehicle, asking_price_inr: 595000,
        },
        images: imageRecords,
        stages: {
          ocr: { status: 'available', result_count: 1 },
          damage_detection: {
            status: 'completed_with_findings', finding_count: 3,
            image_results: damageImageResults,
          },
          pricing: { status: 'available', estimate_count: 1 },
        },
        condition_assessment: {
          category: 'good', inspection_status: 'available',
          requires_human_review: false, finding_count: 3,
        },
        pricing_decision: {
          status: 'provided', pricing_eligible: true,
          customer_facing_estimate_inr: 485000, condition_category: 'good',
          condition_adjustment_inr: -34700, repair_deduction_inr: 34700,
          base_ml_estimate_inr: 520000, human_review_required: false,
          preliminary_base_estimate_inr: 520000,
        },
        ocr_results: [{ status: 'completed', text: 'DEMO-RJ14-SWIFT-VXI-2021' }],
        registration_lookup_results: [],
        vehicle_details_lookup: { status: 'available', details: lookupDetails, field_provenance: vehicleProvenance },
        vehicle_details_provenance: vehicleProvenance,
        damage_findings: damageFindings,
        price_estimates: [{
          id: 'demo-estimate', amount: estimateAmount, currency: 'INR',
          method: 'xgboost_pipeline_log1p_expm1',
          model_name: 'Vehicle IQ research model · synthetic demo input',
          vehicle, provenance: vehicleProvenance,
        }],
        market_valuation: {
          status: 'available', evidence_count: 4, market_asking_price_range: [510000, 545000],
          market_research_results: marketListings,
          limitations: ['All listings are synthetic demonstration data; no live market retrieval was performed.'],
        },
        buyer_recommendation: {
          status: 'negotiate', asking_price_inr: 595000,
          ml_estimate_inr: '485000.00', absolute_difference_inr: 110000,
          difference_percent_of_ml_estimate: 22.68, market_evidence_available: true,
          negotiation_target_range_inr: [490000, 510000],
          risk_level: 'medium',
          explanation: 'The car is in good overall condition with three minor surface defects and a reasonable ownership history, but the seller\'s asking price sits about ₹1.10 lakh above our condition-adjusted estimate. Negotiation is worth pursuing.',
          next_steps: [
            'Verify the vehicle documents and registration in person before committing.',
            'Use the two panel repairs as leverage to negotiate toward ₹4.90–5.10 lakh.',
            'Arrange a pre-purchase mechanical check of the engine, clutch, and suspension.',
            'Check the PUC and insurance validity dates; renew before purchase.',
          ],
          limitations: [
            'All vehicle details, photos, findings, and listings are synthetic demonstration data.',
            'The model estimate and repair costs are illustrative and not verified market value.',
            'No live provider, listing, or inspection API was queried for this sample.',
          ],
        },
        llm_narrative: {
          vehicle_overview: 'This is a 2021 Maruti Suzuki Swift VXi, a 1.2L petrol hatchback with a manual transmission. Registration reference (demo): DEMO-RJ14-SWIFT-VXI-2021, Jaipur (RJ14). One owner, 42,000 km on the odometer, Pearl White exterior, and a clean, stock interior.',
          overall_condition_summary: 'Overall condition is good for its age. The exterior shows three localized cosmetic defects, and the interior and mechanical areas appear well maintained. No evidence of major structural or mechanical issues is present in the provided images.',
          detected_damage_explanation: 'Three findings were recorded:\n- Front bumper dent (moderate, 91% confidence)\n- Left front door dent (mild, 87% confidence)\n- Rear bumper scratches (minor, 84% confidence)',
          potential_inspection_risks: 'Repair costs for the identified defects are estimated at around ₹34,700. The front bumper dent may require paint work and the door dent a small panel repair. Recheck the engine, clutch, and suspension for wear at this mileage.',
          buyer_recommendations: 'Recommendation: NEGOTIATE. The asking price of ₹5.95 lakh exceeds the condition-adjusted estimate of about ₹4.85 lakh. A fair purchase range is ₹4.90–5.10 lakh.',
          price_estimate_explanation: 'The research model estimate for a well-maintained 2021 Swift VXi is about ₹5.20 lakh. After adjusting for the identified repairs (₹34,700), the condition-adjusted resale estimate is about ₹4.85 lakh.',
          missing_information_and_limitations: 'This is a synthetic demonstration. No live provider or listing data was queried, and the figures shown are illustrative, not verified market value.',
          vehicle_identity_and_lookup_summary: 'Vehicle identity details in this sample are synthetic and were not retrieved from a live lookup provider.',
          market_valuation_explanation: 'Comparable synthetic listings for 2021 Swift hatchbacks range from ₹4.85 lakh to ₹5.45 lakh, with clean examples around ₹5.10–5.45 lakh.',
        },
      },
    };
  }

  function sampleExtrasShell() {
    let shell = $('sample-extras');
    if (!shell) {
      shell = node('div', 'sample-extras');
      const footnote = document.querySelector('.report-footnote');
      if (footnote) footnote.parentNode.insertBefore(shell, footnote);
      else document.querySelector('#report-shell').append(shell);
    }
    return shell;
  }

  function removeReportShell(id) {
    document.querySelector('#' + id)?.remove();
  }

  // Make sample and real report rendering mutually exclusive: before rendering a
  // sample report, drop any DOM left behind by a real assessment (its extras shell
  // and its standalone summary card); before rendering a real report, drop the
  // sample extras shell. This is the core fix for sample/real DOM contamination.
  function enterSampleRenderMode() {
    removeReportShell('real-extras');
    document.querySelector('.summary-card.real-summary')?.remove();
  }

  function enterRealRenderMode() {
    removeReportShell('sample-extras');
  }

  function renderSamplePremium(workflow) {
    enterSampleRenderMode();
    const report = workflow?.stages?.report?.result?.report_data || {};
    const assessment = report.assessment || {};
    const vehicle = assessment.vehicle_details || {};
    const decision = report.pricing_decision || {};
    const recommendation = report.buyer_recommendation || {};
    const findings = Array.isArray(report.damage_findings) ? report.damage_findings : [];
    const images = Array.isArray(report.images) ? report.images : [];

    const estimate = Number(decision.customer_facing_estimate_inr) || Number(recommendation.ml_estimate_inr) || 0;
    const base = Number(decision.base_ml_estimate_inr) || Number(decision.preliminary_base_estimate_inr) || 0;
    const repairTotal = findings.reduce((sum, finding) => sum + (Number(finding.repair_cost_inr) || 0), 0);
    const asking = Number(recommendation.asking_price_inr) || 0;
    const diff = asking - estimate;
    const pct = estimate > 0 ? (diff / estimate) * 100 : 0;
    const target = recommendation.negotiation_target_range_inr || [];

    // Identity card (premium visual summary) inserted right after the price hero.
    const identity = node('section', 'report-card identity-card');
    identity.setAttribute('aria-labelledby', 'identity-card-title');
    const idHead = node('div', 'report-card-heading identity-heading');
    idHead.append(node('span', 'report-index', '★'));
    const idTitleBlock = node('div');
    idTitleBlock.append(node('h3', 'identity-card-title', 'Vehicle identity card'));
    idTitleBlock.append(node('p', '', 'Premium summary · synthetic vehicle'));
    idHead.append(idTitleBlock);
    idHead.append(node('span', 'verdict-chip negotiate', 'NEGOTIATE'));
    identity.append(idHead);

    const idBody = node('div', 'identity-body');
    const idLine = node('div', 'identity-vehicle-line');
    idLine.append(node('h4', '', `${vehicle.registration_year || '2021'} ${vehicle.make || 'Maruti Suzuki'} ${vehicle.model || 'Swift'} ${vehicle.variant || 'VXi'}`));
    idLine.append(node('p', 'identity-reg', 'Registration reference (demo): ' + (assessment.registration_number || 'DEMO-RJ14-SWIFT-VXI-2021')));
    idBody.append(idLine);

    const chips = [
      [vehicle.fuel_type || 'Petrol'],
      [vehicle.transmission || 'Manual'],
      ['Engine ' + (vehicle.engine_cc || 1197) + ' cc'],
      [vehicle.max_power_bhp ? vehicle.max_power_bhp + ' bhp' : '88.5 bhp'],
      [vehicle.mileage_kmpl ? vehicle.mileage_kmpl + ' km/l' : '21.5 km/l'],
      [vehicle.odometer_km ? Math.round(Number(vehicle.odometer_km)).toLocaleString('en-IN') + ' km' : '42,000 km'],
      [vehicle.owner_count ? vehicle.owner_count + ' owner' : '1 owner'],
      [vehicle.colour || 'Pearl White'],
    ];
    const chipRow = node('div', 'identity-chips');
    chips.forEach(([text]) => chipRow.append(node('span', 'identity-chip', text)));
    idBody.append(chipRow);

    const factGrid = node('div', 'identity-facts');
    const idFacts = [
      ['RTO / city', vehicle.rto || 'Jaipur (RJ14)'],
      ['Registered', vehicle.registration_date || '15 Jun 2021'],
      ['Insurance valid to', vehicle.insurance_expiry || '14 Jun 2024'],
      ['PUC valid to', vehicle.puc_valid_until || '30 May 2024'],
      ['Seller type', vehicle.seller_type || 'Individual'],
      ['Asking price', money(asking)],
      ['Condition-adjusted estimate', money(estimate)],
      ['Recommended range', target.length === 2 ? `${money(target[0])} – ${money(target[1])}` : '—'],
    ];
    idFacts.forEach(([label, value]) => {
      const fact = node('div', 'vehicle-fact');
      fact.append(node('span', 'fact-label', label), node('span', 'fact-value', String(value)));
      factGrid.append(fact);
    });
    idBody.append(factGrid);
    identity.append(idBody);
    document.querySelector('.identity-card')?.remove();
    const overview = $('report-overview');
    if (overview) overview.insertAdjacentElement('afterend', identity);

    const shell = sampleExtrasShell();
    shell.replaceChildren();

    // Photo gallery.
    const captions = {
      'demo-front': 'Front exterior · reference photo',
      'demo-left': 'Left side · reference photo',
      'demo-right': 'Right side · reference photo',
      'demo-interior': 'Dashboard / interior · reference photo',
      'demo-bumper-damage': 'Front bumper area · reference photo',
      'demo-door-dent': 'Door / body panel · reference photo',
    };
    const gallery = node('section', 'report-card gallery-card');
    const gHead = node('div', 'report-card-heading');
    gHead.append(node('span', 'report-index', '05'));
    const gTitle = node('div');
    gTitle.append(node('h3', '', 'Photo gallery'));
    gTitle.append(node('p', '', 'Illustrative reference photographs — not the sample vehicle'));
    gHead.append(gTitle, node('span', 'result-status', '6 reference photos'));
    gallery.append(gHead);
    const gridEl = node('div', 'gallery-grid');
    images.forEach(image => {
      const cell = node('figure', 'gallery-item');
      const img = document.createElement('img');
      img.src = image.src || '';
      img.alt = captions[image.id] || image.original_filename || 'Vehicle photograph';
      img.loading = 'lazy';
      const fig = node('figcaption', '', captions[image.id] || image.original_filename || 'View');
      cell.append(img, fig);
      gridEl.append(cell);
    });
    gallery.append(gridEl);
    gallery.append(node('p', 'quiet-copy', 'These are illustrative reference photographs of a similar vehicle, shown for display only. They are not from the demo vehicle and are not actual customer uploads. All damage findings in this report remain synthetic model outputs and were not detected on these photographs.'));
    shell.append(gallery);

    // Valuation comparison.
    const compare = node('section', 'report-card compare-card');
    const cHead = node('div', 'report-card-heading');
    cHead.append(node('span', 'report-index', '06'));
    const cTitle = node('div');
    cTitle.append(node('h3', '', 'Valuation comparison'));
    cTitle.append(node('p', '', 'Synthetic figures — how the price is built'));
    cHead.append(cTitle, node('span', 'result-status', 'Synthetic'));
    compare.append(cHead);
    const rows = [
      ['Research model estimate (base)', money(base), ''],
      ['Repair deduction for identified defects', '−' + money(repairTotal), 'neg'],
      ['Condition-adjusted resale estimate', money(estimate), 'accent'],
      ["Seller's asking price", money(asking), 'warn'],
      ['Difference vs condition-adjusted estimate', '+' + money(Math.round(diff)) + ' (' + pct.toFixed(1) + '%)', 'warn'],
      ['Recommended target negotiation range', target.length === 2 ? `${money(target[0])} – ${money(target[1])}` : '—', 'hint'],
    ];
    const table = node('div', 'compare-rows');
    rows.forEach(([label, value, tone]) => {
      const row = node('div', 'compare-row');
      row.append(node('span', 'compare-label', label), node('strong', 'compare-value ' + tone, value));
      table.append(row);
    });
    compare.append(table);
    compare.append(node('p', 'quiet-copy', 'Every price above is synthetic demonstration data. No live market API or real listing was queried. Figures are illustrative and not a guaranteed valuation.'));
    shell.append(compare);

    // Risk indicators.
    const risk = node('section', 'report-card risk-card');
    const rHead = node('div', 'report-card-heading');
    rHead.append(node('span', 'report-index', '07'));
    const rTitle = node('div');
    rTitle.append(node('h3', '', 'Risk indicators'));
    rTitle.append(node('p', '', 'Synthetic risk read from condition, documents and pricing'));
    rHead.append(rTitle, node('span', 'result-status', 'Medium overall'));
    risk.append(rHead);
    const risks = [
      ['Cosmetic body damage (front bumper dent)', 'moderate', 'One localized dent with paint cracking on the front bumper.'],
      ['Minor panel defects (door dent, rear scuffs)', 'low', 'Shallow crease and surface scratches; cosmetic only.'],
      ['Insurance lapsed', 'high', 'Policy shows expiry 14 Jun 2024 — renew before driving or purchase.'],
      ['Pollution (PUC) certificate expired', 'medium', 'Valid until 30 May 2024; obtain a fresh PUC.'],
      ['Single owner · 42,000 km', 'low', 'Low documented usage for a 2021 vehicle is favourable.'],
    ];
    const riskList = node('ul', 'risk-list');
    risks.forEach(([title, level, note]) => {
      const li = node('li', 'risk-item ' + level);
      li.append(node('span', 'risk-dot', ''), (() => { const t = node('div', 'risk-text'); t.append(node('strong', '', title), node('span', '', note)); return t; })());
      riskList.append(li);
    });
    risk.append(riskList);
    shell.append(risk);

    // Buy recommendation summary + disclaimers.
    const summary = node('section', 'report-card summary-card');
    const sHead = node('div', 'report-card-heading');
    sHead.append(node('span', 'report-index', '08'));
    const sTitle = node('div');
    sTitle.append(node('h3', '', 'Buy recommendation & disclaimers'));
    sTitle.append(node('p', '', 'Final verdict for this synthetic case study'));
    sHead.append(sTitle, node('span', 'verdict-chip negotiate', 'NEGOTIATE'));
    summary.append(sHead);
    const story = node('div', 'summary-story');
    story.append(node('p', '', 'This 2021 Swift VXi is in good overall condition for its age: one owner, an honest kilometre count, and only cosmetic bodywork needed. The seller\u2019s asking price, however, sits about ₹1.10 lakh above the condition-adjusted resale estimate, so the right move is to negotiate toward ₹4.90–5.10 lakh after confirming the documents and arranging a pre-purchase mechanical check.'));
    summary.append(story);
    const disclaimer = node('div', 'synthetic-disclaimer');
    disclaimer.append(node('strong', '', 'SYNTHETIC DEMONSTRATION — NOT A REAL VEHICLE INSPECTION'));
    disclaimer.append(node('p', '', 'The vehicle, registration, photographs, damage findings, model outputs, listings and prices in this report are entirely fictional demo data produced for portfolio display. No live lookup, OCR, damage-inference, market or valuation API was queried. These results are not evidence about any real vehicle and are not a substitute for an independent inspection.'));
    summary.append(disclaimer);
    shell.append(summary);
    placeNarrativeLast();
  }

  function realExtrasShell() {
    let shell = $('real-extras');
    if (!shell) {
      shell = node('div', 'real-extras');
      const footnote = document.querySelector('.report-footnote');
      if (footnote) footnote.parentNode.insertBefore(shell, footnote);
      else document.querySelector('#report-shell').append(shell);
    }
    return shell;
  }

  function renderRealIdentityCard(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const assessment = report.assessment || {};
    const lookup = report.vehicle_details_lookup || {};
    const submitted = assessment.vehicle_details || {};
    const recommendation = report.buyer_recommendation || {};
    const details = lookup.status === 'available' ? (lookup.details || {}) : {};

    const hasVerifiedMakeModel = details.make || details.model || details.registration_number;
    const hasSubmittedMakeModel = submitted.make || submitted.model || submitted.variant;
    if (!hasVerifiedMakeModel && !hasSubmittedMakeModel) return null;

    const lkState = deriveLookupState(workflow, assessment.registration_number);
    const lookupUnavailable = lkState.state === 'failed_provider_unavailable' || lkState.state === 'skipped_no_candidate';
    const em = v => v !== null && v !== undefined && String(v).trim() !== '' ? v : null;
    const pick = (verifyKey, submitKeys) => em(details[verifyKey])
      || (submitKeys || []).map(k => em(submitted[k])).find(Boolean) || null;

    const make = pick('make', ['make']) || pick(null, ['brand']);
    const model = pick('model', ['model']);
    const variant = pick('variant', ['variant']);
    // Model year: prefer a trusted model/spec year over the provider-reported
    // manufacturing_year, which some providers populate from a registration-year
    // alias (e.g. regyear). A registration-year alias is never treated as proof
    // of manufacturing/model year. Registration year is preserved separately.
    const registrationYear = em(submitted.registration_year)
      || (em(submitted.registration_date) ? String(em(submitted.registration_date)).slice(0, 4) : null)
      || (em(details.registration_date) ? String(em(details.registration_date)).slice(0, 4) : null)
      || em(details.registration_year)
      || em(details.year);
    const modelYear = em(submitted.model_year)
      || em(submitted.spec_year)
      || em(submitted.year)
      || em(details.model_year)
      || em(details.spec_year)
      || (registrationYear && em(details.manufacturing_year) && String(em(details.manufacturing_year)) !== registrationYear
        ? em(details.manufacturing_year)
        : null)
      || (registrationYear && em(submitted.manufacturing_year) && String(em(submitted.manufacturing_year)) !== registrationYear
        ? em(submitted.manufacturing_year)
        : null);
    const fuel = pick('fuel_type', ['fuel_type', 'fuel']);
    const reg = assessment.registration_number || details.registration_number;
    const ask = Number(recommendation.asking_price_inr) || Number(assessment.asking_price_inr) || 0;

    const identity = node('section', 'report-card identity-card');
    identity.setAttribute('aria-labelledby', 'identity-card-title');
    const idHead = node('div', 'report-card-heading identity-heading');
    idHead.append(node('span', 'report-index', '★'));
    const idTitleBlock = node('div');
    idTitleBlock.append(node('h3', 'identity-card-title', 'Vehicle identity card'));
    const ocrStage = report.stages?.ocr || {};
    const ocrUnavailable = ocrStage.status === 'unavailable' || ocrStage.status === 'failed';
    const regSource = assessment.registration_number_source || lookup.source || 'ocr';
    const regManual = regSource === 'manual' || (!reg && lookupUnavailable);
    idTitleBlock.append(node('p', '',
      lookupUnavailable && !regManual ? 'Provider unavailable · details shown are user-supplied' :
      regManual ? 'Registration supplied manually; vehicle details returned by the vehicle API' :
      'Verified and supplied vehicle details'));
    idHead.append(idTitleBlock);
    const statusKey = String(recommendation.status || 'insufficient_evidence').toLowerCase();
    idHead.append(node('span', 'verdict-chip ' + statusKey, String(recommendation.status || 'insufficient_evidence').replace(/_/g, ' ')));
    identity.append(idHead);

    const idBody = node('div', 'identity-body');
    const idLine = node('div', 'identity-vehicle-line');
    const titleLine = [modelYear, make, model, variant].filter(Boolean).join(' ');
    idLine.append(node('h4', '', titleLine || 'Vehicle details'));
    if (reg) idLine.append(node('p', 'identity-reg', 'Registration: ' + reg));
    idBody.append(idLine);

    const chips = [
      [fuel],
      [pick('transmission', ['transmission'])],
      [details.engine_cc ? 'Engine ' + details.engine_cc + ' cc' : (submitted.engine_cc ? 'Engine ' + submitted.engine_cc + ' cc' : null)],
      [details.max_power_bhp ? details.max_power_bhp + ' bhp' : (submitted.max_power_bhp ? submitted.max_power_bhp + ' bhp' : null)],
      [details.mileage_kmpl ? details.mileage_kmpl + ' km/l' : (submitted.mileage_kmpl ? submitted.mileage_kmpl + ' km/l' : null)],
      [submitted.odometer_km != null ? Math.round(Number(submitted.odometer_km)).toLocaleString('en-IN') + ' km' : null],
      [details.owner_count != null ? details.owner_count + ' owner' : (submitted.owner_count != null ? submitted.owner_count + ' owner' : null)],
      [details.colour || submitted.colour],
    ].filter(([v]) => v);
    if (chips.length) {
      const chipRow = node('div', 'identity-chips');
      chips.forEach(([text]) => chipRow.append(node('span', 'identity-chip', text)));
      idBody.append(chipRow);
    }

    const factGrid = node('div', 'identity-facts');
    const provenance = { ...(report.vehicle_details_provenance || {}), ...(lookup.field_provenance || {}) };
    const srcLabel = value => value === 'vehicle_api' ? 'Verified' : value === 'user_input' ? 'Supplied' : 'API-reported';
    const addFact = (label, value, source) => {
      if (value === null || value === undefined || String(value).trim() === '') return;
      const fact = node('div', 'vehicle-fact');
      fact.append(node('span', 'fact-label', label), node('span', 'fact-value', String(value)));
      if (source) fact.append(node('span', 'spec-source', '(' + srcLabel(source) + ')'));
      factGrid.append(fact);
    };
    addFact('Registration number', reg, regManual ? 'user_input' : 'vehicle_api');
    if (regManual) {
      idBody.append(node('p', 'quiet-copy', 'OCR found no readable registration number; the registration was entered manually. It is not OCR-verified.'));
    } else if (ocrUnavailable) {
      idBody.append(node('p', 'quiet-copy', 'OCR found no readable registration number; the registration was supplied through the vehicle lookup.'));
    }
    addFact('Registration year', registrationYear, provenance.registration_year);
    addFact('Brand', make, provenance.make);
    addFact('Model', model, provenance.model);
    addFact('Variant', variant, provenance.variant);
    addFact('Model year', modelYear, provenance.manufacturing_year || provenance.year);
    addFact('Fuel type', fuel, provenance.fuel_type);
    addFact('Engine · cc', details.engine_cc || submitted.engine_cc, provenance.engine_cc);
    addFact('Max power · bhp', details.max_power_bhp || submitted.max_power_bhp, provenance.max_power_bhp);
    addFact('Transmission', details.transmission || submitted.transmission, provenance.transmission);
    addFact('Mileage · km/l', details.mileage_kmpl || submitted.mileage_kmpl, provenance.mileage_kmpl);
    addFact('Odometer', submitted.odometer_km != null ? Math.round(Number(submitted.odometer_km)).toLocaleString('en-IN') + ' km' : null, provenance.odometer_km);
    addFact('Owner count', details.owner_count != null ? details.owner_count : submitted.owner_count, provenance.owner_count);
    addFact('RTO / city', details.rto || submitted.rto, provenance.rto);
    addFact('Colour', details.colour || submitted.colour, provenance.colour);
    addFact('Seller type', submitted.seller_type, 'user_input');
    addFact('Asking price', ask ? money(ask) : null, 'user_input');
    if (lookupUnavailable) {
      factGrid.append(node('p', 'quiet-copy', 'Vehicle details lookup is unavailable (provider quota or service), Shown details are user-supplied and not independently verified.'));
    }
    idBody.append(factGrid);
    identity.append(idBody);
    return identity;
  }

  function renderRealPhotoGallery(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const imageRecords = Array.isArray(report.images) ? report.images : [];
    const findings = Array.isArray(report.damage_findings) ? report.damage_findings : [];
    if (!imageRecords.length) return null;

    const gallery = node('section', 'report-card gallery-card');
    const gHead = node('div', 'report-card-heading');
    gHead.append(node('span', 'report-index', '06'));
    const gTitle = node('div');
    gTitle.append(node('h3', '', 'Submitted photos'));
    gTitle.append(node('p', '', 'Every photo you uploaded, with damage annotations overlaid where the model localised them.'));
    gHead.append(gTitle, node('span', 'result-status', imageRecords.length + ' photo' + (imageRecords.length === 1 ? '' : 's')));
    gallery.append(gHead);
    const gridEl = node('div', 'gallery-grid');
    const svgNamespace = 'http://www.w3.org/2000/svg';
    imageRecords.forEach(image => {
      const cell = node('figure', 'gallery-item');
      const frame = node('div', 'gallery-image-frame');
      const img = document.createElement('img');
      img.loading = 'lazy';
      const photoIndex = imageIds.indexOf(image.id);
      const preview = photoIndex >= 0 ? previewUrls[photoIndex] : null;
      const metaSrc = image.src || image.preview_url || null;
      if (preview) img.src = preview;
      else if (metaSrc) img.src = metaSrc;
      else { img.dataset.imageId = image.id; img.classList.add('condition-photo'); }
      const findingsForImage = findings.filter(f => f.image_id === image.id);
      const outcome = image.inspection_outcome || image.damage_inspection_status;
      let statusText;
      if (findingsForImage.length) statusText = 'Damage detected';
      else if (outcome === 'completed_no_findings') statusText = 'No damage detected';
      else if (outcome === 'failed' || outcome === 'inference_failed') statusText = 'Detection failed';
      else if (outcome === 'unavailable' || outcome === 'inspection_unavailable' || outcome === 'ineligible') statusText = 'Detection unavailable';
      else statusText = 'No detection result';
      const cap = image.original_filename || 'Submitted photo';
      img.alt = cap + ' · ' + statusText;
      frame.append(img);
      const annotation = document.createElementNS(svgNamespace, 'svg');
      annotation.classList.add('damage-annotation-layer');
      annotation.setAttribute('aria-hidden', 'true');
      frame.append(annotation);
      findingsForImage.forEach(finding => {
        const box = finding.bounding_box;
        if (!box || !['x1', 'y1', 'x2', 'y2'].every(key => Number.isFinite(Number(box[key])))) return;
        const addAnnotation = () => {
          if (!img.naturalWidth || !img.naturalHeight) return;
          let { x1, y1, x2, y2 } = Object.fromEntries(['x1', 'y1', 'x2', 'y2'].map(key => [key, Number(box[key])]));
          if ([x1, y1, x2, y2].every(value => value >= 0 && value <= 1)) {
            x1 *= img.naturalWidth; x2 *= img.naturalWidth;
            y1 *= img.naturalHeight; y2 *= img.naturalHeight;
          }
          if (x2 <= x1 || y2 <= y1) return;
          annotation.setAttribute('viewBox', '0 0 ' + img.naturalWidth + ' ' + img.naturalHeight);
          const rect = document.createElementNS(svgNamespace, 'rect');
          rect.setAttribute('x', String(x1)); rect.setAttribute('y', String(y1));
          rect.setAttribute('width', String(x2 - x1)); rect.setAttribute('height', String(y2 - y1));
          rect.classList.add('damage-box');
          rect.setAttribute('aria-label', String(finding.damage_type || 'Damage') + ' detected region');
          annotation.append(rect);
          const conf = Number(finding.confidence);
          const labelText = String(finding.damage_type || 'Damage').replace(/_/g, ' ')
            + (Number.isFinite(conf) && conf >= 0 && conf <= 1 ? ' ' + (conf * 100).toFixed(0) + '%' : '');
          const label = document.createElementNS(svgNamespace, 'text');
          label.setAttribute('x', String(x1)); label.setAttribute('y', String(Math.max(y1 - 4, 12)));
          label.setAttribute('class', 'damage-box-label');
          label.textContent = labelText;
          annotation.append(label);
        };
        if (img.complete) addAnnotation();
        else img.addEventListener('load', addAnnotation, { once: true });
      });
      const fig = node('figcaption', '', cap + ' · ' + statusText);
      fig.classList.add('gallery-status');
      cell.append(frame, fig);
      // Per-image selection: clicking a photo makes it the active image, so an
      // explicit OCR action later runs only on this image and never on all
      // uploaded photos automatically.
      cell.classList.toggle('selected', image.id === selectedImageId);
      cell.setAttribute('aria-pressed', String(image.id === selectedImageId));
      cell.setAttribute('role', 'button');
      cell.tabIndex = 0;
      const selectThisImage = () => {
        selectedImageId = image.id;
        gridEl.querySelectorAll('.gallery-item').forEach(item => {
          const active = item.dataset.imageId === image.id;
          item.classList.toggle('selected', active);
          item.setAttribute('aria-pressed', String(active));
        });
        updateOcrPanel(assessmentId, image.id, findings);
      };
      cell.addEventListener('click', selectThisImage);
      cell.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          selectThisImage();
        }
      });
      cell.dataset.imageId = image.id;
      gridEl.append(cell);
    });
    gallery.append(gridEl);
    const ocrPanel = node('section', 'selected-image-ocr');
    ocrPanel.setAttribute('aria-labelledby', 'selected-image-ocr-title');
    gallery.append(ocrPanel);
    renderOcrPanel(assessmentId, selectedImageId, [], ocrPanel);
    return gallery;
  }

  // Wire an explicit OCR action to the currently selected image only. The
  // single-image OCR endpoint is used; the result is stored keyed by the image
  // id so switching photos never shows another image's extracted text.
  async function updateOcrPanel(assessmentIdValue, imageId, findings) {
    const panel = document.querySelector('.selected-image-ocr');
    if (!panel) return;
    await renderOcrPanel(assessmentIdValue, imageId, findings, panel);
  }

  async function renderOcrPanel(assessmentIdValue, imageId, findings, panel) {
    if (!panel) return;
    if (!imageId) {
      panel.replaceChildren();
      // Customer-facing reports never surface optical character recognition
      // confidence output. Text extraction remains available only as an
      // explicit per-photo action once a photo is selected below.
      panel.append(node('p', 'input-required', 'Select a photo above to extract text from it.'));
      return;
    }
    panel.replaceChildren();
    const head = node('div', 'selected-image-ocr-head');
    head.append(node('span', 'report-index', 'OCR'));
    const title = node('div');
    title.append(node('h3', '', 'Extract text from selected photo'));
    title.append(node('p', '', 'Runs only on the photo you selected.'));
    head.append(title);
    panel.append(head);
    const cta = node('button', 'ocr-action-button', 'Extract text');
    cta.type = 'button';
    const state = ocrResultsByImage[imageId];
    const setStatus = (message) => {
      panel.querySelector('.ocr-result')?.remove();
      panel.append(node('p', 'ocr-result', message));
    };
    cta.addEventListener('click', async () => {
      cta.disabled = true;
      cta.textContent = 'Extracting…';
      try {
        const data = await post(`/${encodeURIComponent(assessmentIdValue)}/images/${encodeURIComponent(imageId)}/ocr`, {
          timeoutMs: 90_000,
        });
        ocrResultsByImage[imageId] = { status: 'completed', text: data.text, confidence: data.confidence };
        cta.disabled = false;
        cta.textContent = 'Extract text again';
        renderOcrResult(panel, ocrResultsByImage[imageId]);
      } catch (error) {
        ocrResultsByImage[imageId] = { status: 'failed', error: error.message };
        cta.disabled = false;
        cta.textContent = 'Extract text';
        renderOcrResult(panel, ocrResultsByImage[imageId]);
      }
    });
    const actions = node('div', 'ocr-actions');
    actions.append(cta);
    panel.append(actions);
    if (state) renderOcrResult(panel, state);
  }

  function renderOcrResult(panel, state) {
    panel.querySelector('.ocr-result')?.remove();
    const result = node('div', 'ocr-result');
    if (!state) return;
    if (state.status === 'completed') {
      result.append(node('p', 'ocr-text', state.text));
      if (Number.isFinite(Number(state.confidence))) {
        result.append(node('p', 'ocr-confidence', `Confidence: ${(Number(state.confidence) * 100).toFixed(0)}%`));
      }
    } else {
      result.append(node('p', 'ocr-error', state.error || 'Text extraction could not be completed.'));
    }
    panel.append(result);
  }

  // Dedicated damage-results gallery. It shows only images with model-generated
  // damage findings (never every uploaded image), keeps the total uploaded count
  // separate, and reports inference failures distinctly instead of treating them
  // as damage-free.
  function renderRealDamageResultsGallery(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const imageRecords = Array.isArray(report.images) ? report.images : [];
    const damageMap = canonicalPerImageDamage(report);
    if (!imageRecords.length) return null;

    const withFindings = imageRecords.filter(image => (damageMap[image.id]?.findings || []).length > 0);
    const failedImages = imageRecords.filter(image =>
      ['failed', 'inference_failed'].includes(damageMap[image.id]?.outcome || image.inspection_outcome || '')
    );

    const card = node('section', 'report-card damage-results-card');
    const head = node('div', 'report-card-heading');
    head.append(node('span', 'report-index', '05'));
    const titleBlock = node('div');
    titleBlock.append(node('h3', '', 'Damage results'));
    titleBlock.append(node('p', '', 'Only images with detected damage are shown here.'));
    head.append(titleBlock, node('span', 'result-status', imageRecords.length + ' photo' + (imageRecords.length === 1 ? '' : 's') + ' uploaded'));
    card.append(head);

    if (!withFindings.length) {
      card.append(node('p', 'quiet-copy', 'No damage detected in the uploaded images.'));
    } else {
      const grid = node('div', 'gallery-grid');
      withFindings.forEach(image => {
        const cell = node('figure', 'gallery-item');
        const frame = node('div', 'gallery-image-frame');
        const img = document.createElement('img');
        img.loading = 'lazy';
        const preview = image.src || image.preview_url || null;
        if (preview) img.src = preview;
        else { img.dataset.imageId = image.id; img.classList.add('condition-photo'); }
        img.alt = (image.original_filename || 'Submitted photo') + ' · Damage detected';
        frame.append(img);
        cell.append(frame, node('figcaption', 'gallery-status', (image.original_filename || 'Submitted photo') + ' · Damage detected'));
        grid.append(cell);
      });
      card.append(grid);
    }
    if (failedImages.length) {
      card.append(node('p', 'quiet-copy', `${failedImages.length} image${failedImages.length === 1 ? '' : 's'} had a detection failure and are not included above.`));
    }
    return card;
  }

  function renderRealValuationComparison(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const decision = report.pricing_decision || {};
    const recommendation = report.buyer_recommendation || {};
    const assessment = report.assessment || {};
    const eligible = decision.pricing_eligible === true;
    const base = decision.base_ml_estimate_inr != null ? decision.base_ml_estimate_inr : decision.preliminary_base_estimate_inr;
    const adjusted = decision.customer_facing_estimate_inr;
    const repairDeduction = decision.repair_deduction_inr;
    const ask = recommendation.asking_price_inr != null ? recommendation.asking_price_inr : assessment.asking_price_inr;
    const diff = recommendation.absolute_difference_inr;
    const pct = recommendation.difference_percent_of_ml_estimate;
    const target = recommendation.negotiation_target_range_inr;

    const compare = node('section', 'report-card compare-card');
    const cHead = node('div', 'report-card-heading');
    cHead.append(node('span', 'report-index', '07'));
    const cTitle = node('div');
    cTitle.append(node('h3', '', 'Valuation comparison'));
    cTitle.append(node('p', '', 'How the price is built from available evidence'));
    cHead.append(cTitle, node('span', 'result-status', eligible ? 'Estimate available' : 'Valuation withheld'));
    compare.append(cHead);

    const rows = node('div', 'compare-rows');
    const row = (label, value, tone) => {
      const r = node('div', 'compare-row');
      r.append(node('span', 'compare-label', label), node('strong', 'compare-value ' + (tone || ''), value));
      rows.append(r);
    };

    const n = v => v !== null && v !== undefined && Number.isFinite(Number(v)) && Number(v) > 0 ? Number(v) : null;
    const baseN = n(base), adjustedN = n(adjusted), repairN = n(repairDeduction), askN = n(ask), diffN = n(diff);

    // Base ML valuation is shown exactly once, whenever a valid model
    // prediction exists, independently of whether a condition-adjusted value
    // was computed. It is never presented as a condition-adjusted figure.
    if (eligible) {
      if (baseN !== null) row('Base ML estimate (not condition-adjusted)', money(baseN), '');
      if (repairN !== null) row('Repair deduction for identified defects', '−' + money(repairN), 'neg');
      if (adjustedN !== null) row('Condition-adjusted resale estimate', money(adjustedN), 'accent');
      if (askN !== null) row("Seller's asking price", money(askN), 'warn');
      if (diffN !== null) row('Difference vs condition-adjusted estimate', '+' + money(diffN) + (pct != null && Number.isFinite(Number(pct)) ? ' (' + Number(pct).toFixed(1) + '%)' : ''), 'warn');
      if (Array.isArray(target) && target.length === 2) row('Recommended target negotiation range', money(Number(target[0])) + ' – ' + money(Number(target[1])), 'hint');
      compare.append(rows);
      compare.append(node('p', 'quiet-copy', 'Figures come from the assessment evidence. Unsupported fields are omitted rather than estimated.'));
      return compare;
    }

    row('Condition-adjusted resale estimate', 'Unavailable', 'warn');
    const pp = report.price_perspective || {};
    const canonical = pp.buyer_facing_estimate_inr != null ? Number(pp.buyer_facing_estimate_inr) : null;
    // When a computed indicative estimate exists it is surfaced as a clearly
    // labelled preliminary/indicative figure, never as an established valuation.
    if (canonical !== null && Number.isFinite(canonical) && canonical > 0) {
      row('Indicative buyer-facing estimate (preliminary)', money(canonical), 'accent');
    }
    if (askN !== null) row("Seller's asking price", money(askN), 'warn');
    if (baseN !== null) row('Base ML estimate (not condition-adjusted)', money(baseN), '');
    compare.append(rows);
    if (baseN !== null) {
      compare.append(node('p', 'quiet-copy', 'Research-only model output. Not a verified market value, professional appraisal, or condition-adjusted resale valuation.'));
    }
    compare.append(node('p', 'quiet-copy', decision.withholding_message || 'A reliable condition-adjusted resale estimate is not available for this vehicle.'));
    if (canonical !== null) {
      compare.append(node('p', 'quiet-copy', pp.buyer_facing_estimate_label || 'The indicative figure is an estimate, not a verified market value or professional appraisal.'));
    }
    return compare;
  }

  function renderRealRiskIndicators(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const findings = Object.values(canonicalPerImageDamage(report)).flatMap(entry => entry.findings);
    const recommendation = report.buyer_recommendation || {};
    const assessment = report.assessment || {};
    const vehicle = assessment.vehicle_details || {};
    const lookup = report.vehicle_details_lookup || {};
    const risks = [];

    findings.forEach(f => {
      const type = String(f.damage_type || 'Visible finding').replace(/_/g, ' ');
      const severity = String(f.severity || 'medium').replace(/_/g, ' ');
      const conf = Number(f.confidence);
      const confText = Number.isFinite(conf) ? ' (' + (conf * 100).toFixed(0) + '% confidence)' : '';
      risks.push({
        title: type + (f.component ? ' · ' + String(f.component).replace(/_/g, ' ') : '') , confText,
        level: severity,
        note: f.description || 'Model-generated finding on an uploaded photo.',
        next: 'Have this area inspected in person before purchase.',
      });
    });

    const repairFound = findings.some(f => f.repair_cost_inr != null);
    if (findings.length && !repairFound) {
      risks.push({ title: 'Repair cost estimate unavailable', level: 'low', note: 'The estimator did not return costs for these findings.', next: 'Obtain a repair quote from a workshop.' });
    }

    [['Insurance', vehicle.insurance_expiry], ['PUC', vehicle.puc_valid_until]].forEach(([what, date]) => {
      if (!date) return;
      const parsed = new Date(date);
      const expired = !Number.isNaN(parsed.getTime()) && parsed.getTime() < Date.now();
      risks.push({
        title: expired ? what + ' expired' : what + ' expiry recorded',
        level: expired ? 'high' : 'medium',
        note: expired
          ? 'Recorded ' + what.toLowerCase() + ' expiry (' + date + ') is in the past. Confirm its current status against the latest documents.'
          : 'Shown valid to ' + date + '; verify current validity before purchase.',
        next: 'Confirm ' + what.toLowerCase() + ' against current documents.',
      });
    });

    if (vehicle.odometer_km != null) {
      const km = Math.round(Number(vehicle.odometer_km)).toLocaleString('en-IN');
      risks.push({ title: 'Odometer ' + km + ' km', level: 'low', note: 'Mileage as used for this assessment.', next: 'Cross-check against service records.' });
    }
    if (vehicle.owner_count != null) {
      risks.push({ title: 'Owner count ' + vehicle.owner_count, level: 'low', note: 'Ownership as reported.', next: 'Confirm ownership chain.' });
    }
    if (['unavailable', 'failed'].includes(lookup.status) || lookup.error_code) {
      risks.push({ title: 'Vehicle identity lookup unavailable', level: 'low', note: lookup.error_code === 'provider_quota_exceeded' ? 'Provider daily quota exceeded; registration details not retrieved.' : 'Registration details could not be verified.', next: 'Check documents manually.' });
    }

    const damageStatus = report.stages?.damage_detection?.status;
    if (damageStatus === 'completed_no_findings') {
      risks.unshift({ title: 'No damage detected', level: 'low', note: 'No damage was detected in the supplied photos.', next: 'Still arrange an in-person inspection.' });
    } else if (damageStatus === 'failed' || damageStatus === 'unavailable') {
      risks.unshift({ title: 'Damage inspection incomplete', level: 'medium', note: 'The damage model could not produce a result for the photos.', next: 'Re-run inspection or inspect in person.' });
    }

    if (!risks.length) return null;
    const risk = node('section', 'report-card risk-card');
    const rHead = node('div', 'report-card-heading');
    rHead.append(node('span', 'report-index', '08'));
    const rTitle = node('div');
    rTitle.append(node('h3', '', 'Risk indicators'));
    rTitle.append(node('p', '', 'Risks from available assessment evidence'));
    rHead.append(rTitle, node('span', 'result-status', recommendation.risk_level ? String(recommendation.risk_level).replace(/_/g, ' ') + ' overall' : 'Review'));
    risk.append(rHead);
    const riskList = node('ul', 'risk-list');
    risks.forEach(r => {
      const li = node('li', 'risk-item ' + (['low', 'medium', 'high'].includes(r.level) ? r.level : 'medium'));
      li.append(node('span', 'risk-dot', ''));
      const t = node('div', 'risk-text');
      t.append(node('strong', '', r.title), node('span', '', r.note));
      if (r.next) t.append(node('span', '', r.next));
      li.append(t);
      riskList.append(li);
    });
    risk.append(riskList);
    return risk;
  }

  function renderRealBuySummary(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const recommendation = report.buyer_recommendation || {};
    const status = recommendation.status || 'insufficient_evidence';
    const statusKey = String(status).toLowerCase();
    const statusMap = recommendationStatusLabel(status);
    const statusLabel = statusMap ? statusMap.label : String(status).replace(/_/g, ' ').toUpperCase();

    const summary = node('section', 'report-card summary-card');
    const sHead = node('div', 'report-card-heading');
    sHead.append(node('span', 'report-index', '09'));
    const sTitle = node('div');
    sTitle.append(node('h3', '', 'Buy recommendation & disclaimers'));
    sTitle.append(node('p', '', 'Final verdict based on available evidence'));
    sHead.append(sTitle, node('span', 'verdict-chip ' + statusKey, statusLabel));
    summary.append(sHead);
    const story = node('div', 'summary-story');
    story.append(node('p', '', recommendation.explanation || 'Not enough evidence is available to make a confident recommendation.'));
    summary.append(story);
    if (Array.isArray(recommendation.next_steps) && recommendation.next_steps.length) {
      const list = node('ul', '');
      recommendation.next_steps.forEach(step => list.append(node('li', '', step)));
      summary.append(list);
    }
    const disclaimer = node('div', 'synthetic-disclaimer');
    disclaimer.append(node('strong', '', 'INSPECTION LIMITATIONS & DISCLAIMERS'));
    const lines = [
      'This report is based on automated analysis of the uploaded photos and supplied information. It is not a professional mechanical inspection.',
      'Damage findings are model outputs, not confirmed physical damage.',
      'Vehicle identity and pricing data come from the providers and inputs described above; provider-reported fields are not independently verified.',
    ];
    if (Array.isArray(recommendation.limitations) && recommendation.limitations.length) {
      recommendation.limitations.forEach(l => lines.push(String(l)));
    }
    lines.forEach(line => disclaimer.append(node('p', '', line)));
    summary.append(disclaimer);
    return summary;
  }

  function renderRealAssessmentSummary(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const findings = Object.values(canonicalPerImageDamage(report)).flatMap(entry => entry.findings);
    const recommendation = report.buyer_recommendation || {};
    const decision = report.pricing_decision || {};
    const lookup = report.vehicle_details_lookup || {};
    const repairFound = findings.some(f => f.repair_cost_inr != null);
    const lkState = deriveLookupState(workflow, report.assessment?.registration_number);
    const lookupUnavailable = lkState.state === 'failed_provider_unavailable' || lkState.state === 'skipped_no_candidate';
    const valuationWithheld = decision.pricing_eligible !== true;

    const summary = node('section', 'report-card summary-card');
    const sHead = node('div', 'report-card-heading');
    sHead.append(node('span', 'report-index', '★'));
    const sTitle = node('div');
    sTitle.append(node('h3', '', 'Assessment summary'));
    sTitle.append(node('p', '', 'What the available evidence shows so far'));
    sHead.append(sTitle);
    summary.append(sHead);

    const story = node('div', 'summary-story');

    if (findings.length) {
      const list = node('ul', '');
      findings.forEach(f => {
        const type = String(f.damage_type || 'Visible finding').replace(/_/g, ' ');
        const conf = Number(f.confidence);
        const confText = Number.isFinite(conf) ? ' (' + (conf * 100).toFixed(1) + '% confidence)' : '';
        const loc = f.component ? ' · ' + String(f.component).replace(/_/g, ' ') : '';
        list.append(node('li', '', type + loc + confText));
      });
      story.append(node('p', '', 'The damage model returned the following findings from the uploaded photos:'));
      story.append(list);
      if (!repairFound) {
        story.append(node('p', '', 'Repair costs are not available for these findings, so a total repair estimate cannot be given.'));
      }
    }

    if (lookupUnavailable) {
      story.append(node('p', '', 'Vehicle identity could not be verified: the registration lookup was unavailable (provider quota or service). Registration details shown are user-supplied and not independently verified.'));
    }
    if (valuationWithheld) {
      const msg = decision.withholding_message || 'A condition-adjusted resale estimate has been withheld until repair-cost evidence or a professional inspection is available.';
      story.append(node('p', '', msg));
    }

    story.append(node('p', '', 'What this means for a buyer: the model findings are evidence that specific areas should be inspected in person, but they do not establish the vehicle is mechanically sound, unsafe, accident-free, or worth any particular amount. A purchase decision should wait for an in-person inspection and a repair estimate.'));
    story.append(node('p', 'quiet-copy', 'This summary is compiled from the structured findings and provider states above. It is not an AI-generated narrative.'));
    summary.append(story);
    return summary;
  }

  // ---- Indicative Repair Estimate (M-B.18) ----
  // Additive report_data.indicative_repair_estimate field. Rendered as a
  // dedicated report card kept separate from resale valuation, ML valuation,
  // damage severity and condition assessment. Handles the three estimator
  // states (available/partial/unavailable) and never shows unavailable as ₹0.

  const ESTIMATE_REASON_CODES = new Set([
    'unknown_damage_category', 'insufficient_severity_evidence', 'severe_damage',
    'component_identity_missing', 'repair_vs_replacement_unset', 'vehicle_unknown',
    'no_applicable_price_reference', 'labour_unavailable_no_evidence_no_assumption',
    'tax_unavailable_no_tax_configuration', 'other_charges_not_estimated_no_evidence',
    'parts_cost_from_eligible_evidence',
  ]);

  function estimateRange(raw) {
    if (!Array.isArray(raw) || raw.length !== 2) return null;
    const low = Number(raw[0]);
    const high = Number(raw[1]);
    if (!Number.isFinite(low) || !Number.isFinite(high)) return null;
    return [low, high];
  }

  function estimateRangeLabel(range) {
    return range ? `${money(range[0])} – ${money(range[1])}` : '';
  }

  function estimateStatusLabel(status) {
    if (status === 'available') return ['Complete range', ''];
    if (status === 'partial') return ['Partial range', 'warn'];
    return ['Unavailable', 'muted'];
  }

  function renderIndicativeEstimateItem(estimate, index) {
    const item = node('div', 'estimate-item');
    const basis = (estimate && typeof estimate === 'object' && estimate.damage_basis) || {};
    const component = basis.component;
    const status = String(estimate?.estimate_status || 'unavailable');
    const [statusLabel, statusTone] = estimateStatusLabel(status);

    const subHead = node('div', 'estimate-item-heading');
    subHead.append(node('strong', '', component ? String(component).replace(/_/g, ' ') : `Repair area ${index + 1}`));
    const badge = node('span', 'result-status', statusLabel);
    if (statusTone) badge.dataset.tone = statusTone;
    subHead.append(badge);
    item.append(subHead);

    if (status === 'unavailable') {
      const reasons = Array.isArray(estimate?.limitations) ? estimate.limitations : [];
      const prose = reasons
        .filter(text => !ESTIMATE_REASON_CODES.has(String(text).trim()))
        .join(' ')
        .trim();
      item.append(node('p', 'quiet-copy', prose || 'A defensible indicative estimate could not be produced for this damage finding.'));
      if (estimate?.requires_professional_inspection) {
        item.append(node('p', 'inspection-warn', 'Professional inspection is required for this severe or structural damage.'));
      }
      item.append(node('p', 'estimate-disclaimer', 'No cost figure is estimated for this finding. This is not a ₹0 result.'));
      return item;
    }

    const totalRange = estimateRange(estimate?.total_cost_range);
    if (totalRange) {
      const total = node('div', 'estimate-total' + (estimate?.total_complete ? ' complete' : ' partial'));
      total.append(node('span', '', 'Estimated total'));
      total.append(node('strong', '', estimateRangeLabel(totalRange)));
      item.append(total);
    }

    const breakdown = node('div', 'estimate-breakdown');
    [
      ['Parts', estimate?.parts_cost_range, 'evidence'],
      ['Labour', estimate?.labour_cost_range, null],
      ['Taxes', estimate?.tax_range, null],
      ['Other charges', estimate?.other_charges_range, null],
    ].forEach(([label, rawRange, tone]) => {
      const range = estimateRange(rawRange);
      const row = node('div', 'estimate-row');
      row.append(node('span', 'estimate-row-label', label));
      if (range) {
        row.append(node('strong', 'estimate-row-value' + (tone ? ` ${tone}` : ''), estimateRangeLabel(range)));
      } else {
        row.append(node('span', 'estimate-row-missing', 'Not estimated'));
      }
      breakdown.append(row);
    });
    item.append(breakdown);

    const assumptions = Array.isArray(estimate?.assumptions) ? estimate.assumptions : [];
    if (assumptions.length) {
      const list = node('ul', 'estimate-note-list');
      assumptions.forEach(text => {
        list.append(node('li', /Provisional/.test(text) ? 'estimate-provisional' : '', text));
      });
      item.append(list);
    }

    const limitations = (Array.isArray(estimate?.limitations) ? estimate.limitations : [])
      .filter(text => !ESTIMATE_REASON_CODES.has(String(text).trim()));
    if (limitations.length) {
      const list = node('ul', 'estimate-note-list');
      limitations.slice(0, 6).forEach(text => list.append(node('li', '', text)));
      item.append(list);
    }

    const refs = Array.isArray(estimate?.evidence_references) ? estimate.evidence_references : [];
    if (refs.length) {
      item.append(node('p', 'quiet-copy', 'Evidence references: ' + refs.join(' · ')));
    }

    if (estimate?.requires_professional_inspection) {
      item.append(node('p', 'inspection-warn', 'Professional inspection is recommended for this finding.'));
    }

    const confidence = String(estimate?.confidence_label || 'unavailable');
    item.append(node('p', 'quiet-copy', `Confidence: ${confidence} (deterministic model label; not validated market accuracy).`));
    item.append(node('p', 'estimate-disclaimer', 'Indicative estimate based on assumptions and eligible evidence. It is not a quotation, a confirmed workshop price, or a verified installed repair cost.'));
    return item;
  }

  function renderRealIndicativeEstimate(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const estimates = report.indicative_repair_estimate;
    const demo = report.price_perspective?.demo_repair_allowance;

    // Consolidated demo presentation: when no evidence-backed component estimate
    // exists (all estimates are unavailable), show ONE indicative demo repair
    // allowance section instead of repeating per-finding unavailable cards.
    if (Array.isArray(estimates) && estimates.length
        && estimates.every(e => e?.estimate_status === 'unavailable')
        && demo) {
      return renderDemoRepairAllowance(workflow);
    }

    if (!Array.isArray(estimates) || !estimates.length) return null;

    const card = node('section', 'report-card estimate-card');
    const head = node('div', 'report-card-heading');
    head.append(node('span', 'report-index', '10'));
    const titleBlock = node('div');
    titleBlock.append(node('h3', '', 'Indicative repair estimate'));
    titleBlock.append(node('p', '', 'Assumption-based range · not a workshop quote'));
    const anyComplete = estimates.some(e => e?.estimate_status === 'available');
    const anyPartial = estimates.some(e => e?.estimate_status === 'partial');
    let statusText = 'Unavailable';
    let tone = 'muted';
    if (anyComplete && !anyPartial && estimates.every(e => e?.estimate_status === 'available')) {
      statusText = 'Complete';
      tone = '';
    } else if (anyComplete || anyPartial) {
      statusText = 'Partial';
      tone = 'warn';
    }
    const badge = node('span', 'result-status', statusText);
    if (tone) badge.dataset.tone = tone;
    head.append(badge);
    card.append(head);

    const body = node('div', 'card-content');
    estimates.forEach((estimate, index) => {
      if (!estimate || typeof estimate !== 'object') return;
      body.append(renderIndicativeEstimateItem(estimate, index));
    });
    if (!body.childElementCount) return null;
    card.append(body);
    return card;
  }

  function renderDemoRepairAllowance(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const demo = report.price_perspective?.demo_repair_allowance;
    if (!demo || typeof demo !== 'object') return null;
    const card = node('section', 'report-card estimate-card demo-estimate-card');
    const head = node('div', 'report-card-heading');
    head.append(node('span', 'report-index', '10'));
    const titleBlock = node('div');
    titleBlock.append(node('h3', '', 'Indicative demo repair allowance'));
    titleBlock.append(node('p', '', 'Rule-based demo estimate · not a workshop quote'));
    head.append(titleBlock);
    card.append(head);
    const body = node('div', 'card-content');

    if (demo.status === 'available') {
      const total = node('div', 'estimate-total complete');
      total.append(node('span', '', 'Indicative repair allowance'));
      total.append(node('strong', '', demo.range_text || '₹10,000–₹50,000'));
      body.append(total);
      if (Array.isArray(demo.contributed_findings) && demo.contributed_findings.length) {
        const list = node('ul', 'estimate-note-list');
        list.append(node('li', '', 'Detected findings that contributed: ' + demo.contributed_findings.join(', ')));
        body.append(list);
      }
      if (demo.explanation) body.append(node('p', 'quiet-copy', demo.explanation));
      if (demo.warning) body.append(node('p', 'estimate-disclaimer', demo.warning));
    } else if (demo.status === 'unavailable') {
      body.append(node('p', 'inspection-warn', 'Unavailable — professional inspection required.'));
      body.append(node('p', 'quiet-copy', demo.explanation || 'Severe or structural damage cannot be demo-priced.'));
      body.append(node('p', 'estimate-disclaimer', 'No demo amount is estimated for this finding. This is not a ₹0 result.'));
    } else {
      body.append(node('p', 'quiet-copy', demo.explanation || 'No indicative repair allowance is computed.'));
    }
    card.append(body);
    return card;
  }

  // Single canonical source of per-image damage results. The assessment summary,
  // condition review, damage-results gallery and risk indicators all derive
  // their per-image findings from this map so they cannot diverge. It preserves
  // unavailable/failed detection states and never treats an unavailable
  // detection as "no damage".
  function canonicalPerImageDamage(report) {
    const images = Array.isArray(report.images) ? report.images : [];
    const flatFindings = Array.isArray(report.damage_findings) ? report.damage_findings : [];
    const imageResults = Array.isArray(report.stages?.damage_detection?.image_results)
      ? report.stages.damage_detection.image_results : [];
    const map = {};
    images.forEach(image => {
      map[image.id] = {
        id: image.id, image,
        findings: [],
        outcome: image.inspection_outcome || image.damage_inspection_status || 'unavailable',
        status: image.damage_inspection_status || image.inspection_outcome || 'unavailable',
        category: image.condition_category || null,
      };
    });
    flatFindings.forEach(f => {
      const id = f.image_id;
      if (!id) return;
      if (!map[id]) map[id] = { id, image: { id }, findings: [], outcome: 'completed_with_findings', status: 'completed_with_findings', category: null };
      map[id].findings.push(f);
    });
    imageResults.forEach(r => {
      const id = r.image_id;
      if (!id) return;
      if (!map[id]) map[id] = { id, image: { id }, findings: [], outcome: 'unavailable', status: 'unavailable', category: null };
      map[id].outcome = r.inspection_outcome || r.status || map[id].outcome;
      map[id].status = r.status || r.inspection_outcome || map[id].status;
      if (r.category) map[id].category = r.category;
      if (!map[id].findings.length && Array.isArray(r.findings) && r.findings.length) {
        map[id].findings = r.findings;
      }
    });
    return map;
  }

  function renderRealConditionReview(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const damageMap = canonicalPerImageDamage(report);
    const imageRecords = Array.isArray(report.images) ? report.images : [];
    const ids = imageRecords.map(image => image.id);
    const seen = new Set(ids);
    Object.keys(damageMap).forEach(id => { if (!seen.has(id)) ids.push(id); });
    const entries = ids.map(id => damageMap[id]).filter(Boolean);
    const hasAnyFinding = entries.some(entry => entry.findings.length);
    const allClean = entries.length > 0 && !hasAnyFinding
      && entries.every(entry => ['completed_no_findings', 'completed', 'available'].includes(entry.outcome));
    const card = node('section', 'report-card condition-card');
    const head = node('div', 'report-card-heading');
    head.append(node('span', 'report-index', '02'));
    const titleBlock = node('div');
    titleBlock.append(node('h3', '', 'Condition review'));
    titleBlock.append(node('p', '', 'Visible findings returned from your photos'));
    head.append(titleBlock);
    card.append(head);
    const body = node('div', 'card-content');
    if (!entries.length) {
      body.append(node('p', 'quiet-copy', 'No uploaded image evidence is available for this review.'));
      card.append(body);
      return card;
    }
    if (allClean) {
      body.append(node('p', 'quiet-copy', 'No damage was detected in the uploaded photos.'));
      card.append(body);
      return card;
    }
    const list = node('div', 'condition-image-list');
    entries.forEach(entry => {
      const image = entry.image;
      const imageFindings = entry.findings;
      const outcome = entry.outcome;
      const item = node('article', 'condition-image-card');
      item.dataset.imageId = entry.id;
      const heading = node('div', 'condition-image-heading');
      heading.append(node('h4', '', image.original_filename || 'Submitted photo'));
      const status = node('span', 'condition-outcome', 'Inspection unavailable');
      if (outcome === 'completed_with_findings') {
        status.textContent = imageFindings.length ? 'Damage detected' : 'Findings recorded';
        status.dataset.tone = 'warn';
      } else if (outcome === 'completed_no_findings') {
        status.textContent = 'No visible damage detected';
      } else if (outcome === 'inference_failed' || outcome === 'failed') {
        status.textContent = 'Inspection failed';
        status.dataset.tone = 'warn';
      } else if (outcome === 'completed' || outcome === 'available') {
        status.textContent = imageFindings.length ? 'Damage detected' : 'No visible damage detected';
      }
      item.append(heading, status);
      if (imageFindings.length) {
        const notes = node('ul', 'finding-note-list');
        imageFindings.forEach(f => notes.append(node('li', '', `${f.damage_type || f.component || 'Finding'} — confidence ${Math.round((f.confidence || 0) * 100)}%`)));
        item.append(notes);
      } else if (outcome === 'completed_no_findings' || outcome === 'completed') {
        item.append(node('p', 'quiet-copy', 'This completed visual scan does not establish mechanical or hidden structural condition.'));
      } else if (outcome === 'inference_failed' || outcome === 'failed') {
        item.append(node('p', 'inspection-warn', 'Inference failed for this image; it was not counted as damage-free.'));
      }
      list.append(item);
    });
    card.append(list);
    card.append(body);
    return card;
  }

  function renderRealWhatToConsider(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const recommendation = report.buyer_recommendation || {};
    const limitations = Array.isArray(report.price_perspective?.limitations) ? report.price_perspective.limitations : [];
    const notes = [
      'Inspect the vehicle in person and confirm all documents against originals.',
      'Arrange an independent pre-purchase mechanical inspection before committing.',
      'Model price estimates are research outputs, not a verified market value.',
    ];
    const card = node('section', 'report-card consider-card');
    const head = node('div', 'report-card-heading');
    head.append(node('span', 'report-index', '04'));
    const titleBlock = node('div');
    titleBlock.append(node('h3', '', 'What to consider'));
    titleBlock.append(node('p', '', 'Points to weigh before purchase'));
    head.append(titleBlock);
    card.append(head);
    const body = node('div', 'card-content');
    const list = node('ul', 'consider-list');
    notes.forEach(n => list.append(node('li', '', n)));
    limitations.forEach(lim => list.append(node('li', '', String(lim))));
    body.append(list);
    card.append(body);
    return card;
  }

  function renderRealFinalPricePerspective(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const pp = report.price_perspective;
    if (!pp || typeof pp !== 'object') return null;
    const card = node('section', 'report-card final-price-card');
    const head = node('div', 'report-card-heading');
    head.append(node('span', 'report-index', '11'));
    const titleBlock = node('div');
    titleBlock.append(node('h3', '', 'Final price perspective'));
    titleBlock.append(node('p', '', 'Indicative buyer-facing estimate'));
    head.append(titleBlock);
    card.append(head);
    const body = node('div', 'card-content');
    if (Array.isArray(pp.final_indicative_range_inr) && pp.final_indicative_range_inr.length === 2) {
      const highlight = node('div', 'price-highlight');
      highlight.append(node('small', '', 'FINAL INDICATIVE RANGE · INR'));
      highlight.append(node('strong', '', `${money(pp.final_indicative_range_inr[0])} – ${money(pp.final_indicative_range_inr[1])}`));
      body.append(highlight);
    }
    if (pp.buyer_facing_estimate_inr) {
      const mid = node('div', 'estimate-total complete');
      mid.append(node('span', '', 'Indicative buyer-facing estimate'));
      mid.append(node('strong', '', money(pp.buyer_facing_estimate_inr)));
      body.append(mid);
    }
    body.append(node('p', 'price-disclaimer', 'This is a preliminary, indicative estimate, not a verified market value or a professional appraisal.'));
    if (pp.final_indicative_range_label) body.append(node('p', 'quiet-copy', pp.final_indicative_range_label));
    card.append(body);
    return card;
  }

  function renderPricePerspective(workflow) {
    const report = workflow?.stages?.report?.result?.report_data || {};
    const pp = report.price_perspective;
    if (!pp || typeof pp !== 'object') return null;
    const card = node('section', 'report-card price-perspective-card');
    const head = node('div', 'report-card-heading');
    head.append(node('span', 'report-index', '03'));
    const titleBlock = node('div');
    titleBlock.append(node('h3', '', 'Price perspective'));
    titleBlock.append(node('p', '', 'Buyer-facing view of asking, model and repair-adjusted prices'));
    head.append(titleBlock);
    card.append(head);
    const body = node('div', 'card-content');

    const row = (label, value, tone) => {
      const r = node('div', 'estimate-row');
      r.append(node('span', 'estimate-row-label', label));
      if (value) r.append(node('strong', 'estimate-row-value' + (tone ? ' ' + tone : ''), value));
      else r.append(node('span', 'estimate-row-missing', 'Unavailable'));
      body.append(r);
    };

    row("Seller's asking price", pp.seller_asking_price_inr ? money(pp.seller_asking_price_inr) : null);
    row('Model-estimated vehicle price', pp.model_estimated_price_inr ? money(pp.model_estimated_price_inr) : null);
    row('Indicative repair allowance',
        pp.demo_repair_allowance?.status === 'available' ? pp.demo_repair_allowance.range_text : null);
    row('Repair-adjusted asking price',
        pp.repair_adjusted_asking_price_inr ? money(pp.repair_adjusted_asking_price_inr) : null);

    if (Array.isArray(pp.final_indicative_range_inr) && pp.final_indicative_range_inr.length === 2) {
      const finalRange = node('div', 'price-highlight');
      finalRange.append(node('small', '', 'FINAL INDICATIVE RANGE · INR'));
      finalRange.append(node('strong', '', `${money(pp.final_indicative_range_inr[0])} – ${money(pp.final_indicative_range_inr[1])}`));
      body.append(finalRange);
    }
    if (pp.reference_price_inr) {
      body.append(node('p', 'quiet-copy',
        `Reference price (average of repair-adjusted asking price and model estimate): ${money(pp.reference_price_inr)}.`));
    }
    if (pp.final_indicative_range_label) {
      body.append(node('p', 'price-disclaimer', pp.final_indicative_range_label));
    }
    if (Array.isArray(pp.limitations) && pp.limitations.length) {
      pp.limitations.forEach(t => body.append(node('p', 'quiet-copy', t)));
    }
    card.append(body);
    return card;
  }

  // The AI narrative must appear after all numbered sections but before the
  // report footer. It is created early (during renderMarket); because the extras
  // shell is inserted later, explicitly re-anchor it after the sections.
  function placeNarrativeLast() {
    const shellEl = $('report-shell');
    if (!shellEl) return;
    const narrative = shellEl.querySelector('section.llm-narrative');
    if (!narrative) return;
    const footnote = shellEl.querySelector('.report-footnote');
    if (footnote) footnote.insertAdjacentElement('beforebegin', narrative);
    else shellEl.append(narrative);
  }

  function persistentChild(id) {
    let el = document.getElementById(id);
    if (el) return el;
    el = document.createElement('div');
    el.id = id;
    const foot = document.querySelector('.report-footnote');
    if (foot) foot.insertAdjacentElement('beforebegin', el);
    else {
      const shell = $('report-shell');
      if (shell) shell.append(el);
    }
    return el;
  }

  function renderRealPremium(workflow) {
    enterRealRenderMode();
    const identity = renderRealIdentityCard(workflow);
    const summary = renderRealAssessmentSummary(workflow);
    const overview = $('report-overview');
    if (identity) {
      document.querySelector('.identity-card')?.remove();
      if (overview) overview.insertAdjacentElement('afterend', identity);
    }
    const anchor = identity || overview;
    if (anchor && summary) {
      document.querySelector('#report-shell .summary-card.real-summary')?.remove();
      summary.classList.add('real-summary');
      anchor.insertAdjacentElement('afterend', summary);
    }
    const shell = realExtrasShell();
    shell.replaceChildren();
    // Canonical real-report section order.
    // 01 Vehicle details (identity card), 02 Condition review, 03 Price
    // perspective, 04 What to consider, 05 Damage results, 06 Submitted
    // photos, 07 Valuation comparison, 08 Risk indicators, 09 Buy
    // recommendation & disclaimers, 10 Indicative demo repair allowance,
    // 11 Final price perspective. The AI narrative is appended last, after
    // the shell.
    [renderRealConditionReview, renderPricePerspective, renderRealWhatToConsider, renderRealDamageResultsGallery, renderRealPhotoGallery, renderRealValuationComparison, renderRealRiskIndicators, renderRealBuySummary, renderRealIndicativeEstimate, renderRealFinalPricePerspective].forEach(renderFn => {
      const section = renderFn(workflow);
      if (section) shell.append(section);
    });
    // The real report owns sections 02–11 (built above); drop the static grid's
    // duplicate 02/03/04 cards so each numbered section renders exactly once.
    // Keep the pricing editor in a persistent container outside the extras shell
    // so it survives re-renders (the shell is wiped by replaceChildren above).
    const pricingPrompt = $('pricing-details-prompt');
    if (pricingPrompt) {
      persistentChild('report-pricing-editor').append(pricingPrompt);
    }
    // Drop the static grid's duplicate 02/03/04 cards so each numbered section
    // renders exactly once from the canonical sources built above. Scope the
    // removal strictly to the static .report-grid: the canonical sections are
    // appended into the extras shell (outside the grid), and section 02 reuses
    // the condition-card class, so a broad #report-shell selector would also
    // delete the canonical condition card.
    document.querySelectorAll('.report-grid .condition-card, .report-grid .valuation-card, .report-grid .recommendation-card').forEach(card => card.remove());
    placeNarrativeLast();
  }

  function loadSampleReport(sequence) {
    if (sequence !== routeLoadSequence) return;
    sampleReportActive = true;
    assessmentId = null;
    imageIds = [];
    pricingVehicle = null;
    workflowAssessmentId = 'illustrative-sample';
    latestWorkflow = workflowFromReport(illustrativeSampleReport());
    renderMarket(latestWorkflow);
    renderSamplePremium(latestWorkflow);
    $('report-load-note').hidden = true;
    $('report-shell').focus({ preventScroll: true });
  }

  function routeFor(hash) {
    const path = hash.replace(/^#/, '') || '/';
    if (path === '/' || path === '/dashboard' || path === '/dashboard/') return { page: 'landing' };
    if (path === '/inspect') return { page: 'inspect' };
    if (path === '/how-it-works') return { page: 'how' };
    if (path === '/lookup' || path === '/lookup/') return { page: 'lookup' };
    const inspection = path.match(/^\/inspection\/([^/]+)\/?$/);
    if (inspection) return { page: 'inspection', id: decodeURIComponent(inspection[1]) };
    if (path === '/sample-report' || path === '/sample-report/') return { page: 'report', id: 'sample', sample: true };
    const report = path.match(/^\/report\/([^/]+)\/?$/);
    if (report) return { page: 'report', id: decodeURIComponent(report[1]) };
    return { page: 'error', invalid: true };
  }

  function setPageError(title, message, options = {}) {
    showRouteError(title, message, options);
  }

  async function loadPersistedReport(id, sequence) {
    sampleReportActive = false;
    assessmentId = id;
    const assessment = await get(`/${encodeURIComponent(id)}`);
    const savedReport = await get(`/${encodeURIComponent(id)}/report`, { allow404: true });
    if (sequence !== routeLoadSequence) return;
    if (savedReport) {
      latestWorkflow = workflowFromReport(savedReport);
      workflowAssessmentId = id;
      imageIds = (savedReport.report_data?.images || []).map(image => image.id);
      selectedImageId = null;
      Object.keys(ocrResultsByImage).forEach(key => delete ocrResultsByImage[key]);
      pricingVehicle = null;
      renderMarket(latestWorkflow);
      renderRealPremium(latestWorkflow);
      await loadPersistedEvidence(id);
      $('report-load-note').hidden = true;
      $('report-shell').focus({ preventScroll: true });
      return;
    }
    if (latestWorkflow && workflowAssessmentId === id) {
      renderMarket(latestWorkflow);
      renderRealPremium(latestWorkflow);
      $('report-load-note').textContent = 'A saved report is not available. These results are from the current review session only.';
      $('report-load-note').hidden = false;
      return;
    }
    setPageError('Your report is not ready yet.', 'We could not find a saved review for this car. Continue the inspection to prepare one.', { continuePath: `/inspection/${encodeURIComponent(assessment.id)}` });
  }

  async function loadPersistedEvidence(id) {
    const images = [...document.querySelectorAll('.condition-photo[data-image-id]')];
    await Promise.all(images.map(async image => {
      const imageId = image.dataset.imageId;
      const content = await getImageContent(id, imageId);
      if (!content || !image.isConnected) return;
      const url = URL.createObjectURL(content);
      previewUrls.push(url);
      image.src = url;
      image.removeAttribute('data-image-id');
      const original = [...document.querySelectorAll('.condition-original[data-image-id]')]
        .find(link => link.dataset.imageId === imageId);
      if (original) {
        original.href = url;
        original.removeAttribute('data-image-id');
      }
    }));
  }

  async function resumeInspection(id, sequence, justUploadedImageIds = null, vehicle = null, registrationPrefill = '', ocrImageId = null) {
    assessmentId = id;
    showOverlay('Getting your review ready');
    let manualRegistrationAlreadySaved = false;
    try {
      if (Array.isArray(justUploadedImageIds) && justUploadedImageIds.length > 0) {
        imageIds = justUploadedImageIds;
      } else {
        const savedReport = await get(`/${encodeURIComponent(id)}/report`, { allow404: true });
        if (sequence !== routeLoadSequence) return;
        if (savedReport) {
          await closeOverlay({ complete: true, message: 'Your saved review is ready' });
          if (sequence === routeLoadSequence) {
            location.hash = `/report/${encodeURIComponent(id)}`;
          }
          return;
        }

        const assessment = await get(`/${encodeURIComponent(id)}`);
        manualRegistrationAlreadySaved = assessment.vehicle_details?.registration_number_source === 'manual';
        if (!registrationPrefill && manualRegistrationAlreadySaved) {
          registrationPrefill = assessment.registration_number || '';
        }
        const images = await get(`/${encodeURIComponent(id)}/images`);
        if (sequence !== routeLoadSequence) return;
        if (!Array.isArray(images) || images.length < 1) {
          await closeOverlay({ message: 'No photos were found for this review.' });
          setPageError('No photos to review.', 'This inspection does not have any uploaded photos. Start a new review and add at least one image.');
          return;
        }
        imageIds = images.map(image => image.id);
      }
      updateOverlay('Taking a closer look at your photos');
      const workflowPayload = { image_ids: imageIds };
      // Carry the upload-time OCR selection into the workflow so OCR runs
      // automatically on the designated image instead of asking the user to
      // pick a photo again from the report.
      if (ocrImageId && imageIds.includes(ocrImageId)) {
        workflowPayload.ocr_image_id = ocrImageId;
      }
      const vehicleDetails = vehicle || pricingVehicle;
      if (vehicleDetails && Object.keys(vehicleDetails).length) {
        workflowPayload.vehicle = vehicleDetails;
      }
      const workflow = await post(`/${encodeURIComponent(id)}/workflow`, {
        json: workflowPayload,
        timeoutMs: 180_000,
      });
      if (sequence !== routeLoadSequence) return;
      latestWorkflow = workflow;
      workflowAssessmentId = id;
      if (!manualRegistrationAlreadySaved && workflowHasOcrCandidate(workflow)) {
        await closeOverlay();
        if (sequence === routeLoadSequence) {
          const ocrCandidate = ocrRegistrationCandidate(workflow);
          showRegistrationDialog(
            ocrCandidate || registrationPrefill,
            ocrCandidate
              ? 'OCR detected this number, but it is not confirmed. Please verify and correct before continuing.'
              : '',
          );
        }
        return;
      }
      // OCR produced no usable registration candidate (no readable plate text).
      // Prompt for manual entry so the inspection can still continue through a
      // documented registration path instead of silently skipping identity.
      if (!manualRegistrationAlreadySaved && workflowLacksUsableRegistration(workflow)) {
        await closeOverlay();
        if (sequence === routeLoadSequence) {
          showRegistrationDialog(registrationPrefill);
        }
        return;
      }
      const complete = workflow.status === 'completed' || workflow.status === 'partial';
      await closeOverlay({ complete, message: complete ? 'Your review is ready' : 'Some review steps could not be completed' });
      if (sequence === routeLoadSequence) await navigate(`/report/${encodeURIComponent(id)}`);
    } catch (error) {
      if (sequence !== routeLoadSequence) return;
      await closeOverlay({ message: 'We could not continue this review' });
      setPageError(
        error?.status === 401 ? 'This review is not available in the current demo configuration.' : 'We could not continue this review.',
        error instanceof Error ? error.message : 'Check the link and try again.',
        {
          continuePath: error?.status === 401 || error?.status === 404 ? '' : `/inspection/${encodeURIComponent(id)}`,
        },
      );
    }
  }

  async function loadRoute(options = {}) {
    const sequence = ++routeLoadSequence;
    const route = routeFor(window.location.hash);
    if (route.page !== 'inspection' && registrationDialog.open) registrationDialog.close();
    if (route.page !== 'inspection' && !overlay.hidden) {
      overlay.hidden = true;
      overlay.setAttribute('aria-hidden', 'true');
      overlay.classList.remove('complete', 'error', 'closing');
      document.body.classList.remove('modal-open');
    }
    showPage(route.page);
    if (!route.sample) sampleReportActive = false;
    if (route.page === 'error') {
      setPageError('That page could not be found.', 'Check the address or return home to start a new inspection.');
      return;
    }
    if (route.page === 'inspection') {
      await resumeInspection(
        route.id,
        sequence,
        options.imageIds || null,
        options.vehicle || null,
        options.registrationPrefill || '',
        options.ocrImageId || null,
      );
      return;
    }
    if (route.sample) {
      loadSampleReport(sequence);
      return;
    }
    if (route.page === 'report') {
      try {
        await loadPersistedReport(route.id, sequence);
      } catch (error) {
        if (sequence !== routeLoadSequence) return;
        setPageError(
          error?.status === 401 ? 'This report is not available in the current demo configuration.' : 'We could not load this report.',
          error instanceof Error ? error.message : 'Check the link and try again.',
          {
            continuePath: error?.status && error.status < 500 ? '' : `/report/${encodeURIComponent(route.id)}`,
          },
        );
      }
    }
  }

  // ---- Vehicle Lookup (standalone tool) ----
  const lookupForm = $('lookup-form');
  const lookupInput = $('lookup-registration');
  const lookupButton = $('lookup-button');
  const lookupMessage = $('lookup-message');
  const lookupResults = $('lookup-results');
  let lookupInProgress = false;

  function setLookupMessage(message) {
    setMessage(lookupMessage, message);
  }

  async function fetchVehicleLookup(registrationNumber) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 45_000);
    try {
      const response = await fetch(`${LOOKUP_API}/${encodeURIComponent(registrationNumber)}`, {
        signal: controller.signal,
      });
      let data = null;
      try { data = await response.json(); } catch { /* non-JSON body, handled below */ }
      if (!response.ok) {
        if (response.status === 422) throw requestError('This registration number is not in a supported format.', 422);
        if (response.status === 401) throw requestError('This demo is not available with the current server configuration.', 401);
        if (response.status === 429) throw requestError('Please wait a moment before trying again.', 429);
        throw requestError('The lookup service could not be reached. Please try again.', response.status);
      }
      return data;
    } catch (error) {
      if (error?.name === 'AbortError') {
        throw requestError('This lookup took too long. Please try again.', 504);
      }
      throw error;
    } finally {
      window.clearTimeout(timer);
    }
  }

  function lookupSectionStatus(status) {
    if (status === 'available') return ['Available', ''];
    if (status === 'partial') return ['Partial', 'warn'];
    if (status === 'not_found') return ['Not found', 'muted'];
    if (status === 'failed') return ['Failed', 'warn'];
    return ['Unavailable', 'muted'];
  }

  function lookupStatusMeta(status) {
    if (status === 'available') return ['Verified', ''];
    if (status === 'partial') return ['Partial results', 'warn'];
    if (status === 'failed') return ['Could not complete', 'warn'];
    if (status === 'not_found') return ['Not found', 'muted'];
    return ['Unavailable', 'muted'];
  }

  function lookupProviderError(errorCode, fallback) {
    switch (errorCode) {
      case 'provider_quota_exceeded': return `${fallback} Provider quota exceeded.`;
      case 'provider_rejected': return `${fallback} Provider rejected the request.`;
      case 'provider_unavailable': return `${fallback} Provider is currently unavailable.`;
      case 'not_configured': return `${fallback} Not configured.`;
      case 'invalid_response': return `${fallback} Provider returned an invalid response.`;
      case 'provider_error': return `${fallback} Provider error.`;
      default: return fallback;
    }
  }

  function lookupAmount(raw) {
    if (raw === null || raw === undefined || raw === '') return 'Not returned';
    const amount = Number(raw);
    if (!Number.isFinite(amount)) return 'Not returned';
    return new Intl.NumberFormat('en-IN', { style: 'currency', currency: 'INR', maximumFractionDigits: 0 }).format(amount);
  }

  function appendLookupFact(container, label, value) {
    const hasValue = value !== null && value !== undefined && String(value).trim() !== '';
    if (!hasValue) return;
    const row = node('div', 'vehicle-fact');
    row.append(node('span', 'fact-label', label), node('span', 'fact-value', String(value)));
    container.append(row);
  }

  function lookupCard(title, index, badge) {
    const card = node('section', 'report-card lookup-card');
    const heading = node('div', 'report-card-heading');
    heading.append(node('span', 'report-index', index));
    const titleBlock = node('div');
    titleBlock.append(node('h3', '', title));
    heading.append(titleBlock);
    if (badge) heading.append(badge);
    card.append(heading);
    return card;
  }

  function lookupBadge(status) {
    const [label, tone] = lookupSectionStatus(status);
    const badge = node('span', 'result-status', label);
    if (tone) badge.dataset.tone = tone;
    return badge;
  }

  function renderLookupVehicle(specs, registrationNumber, dates = {}) {
    const card = lookupCard('Vehicle Details', '01');
    const facts = node('div', 'vehicle-facts');
    appendLookupFact(facts, 'Registration number', registrationNumber || specs.registration_number);
    const fields = [
      ['rto', 'Registration RTO'],
      ['make', 'Brand'],
      ['model', 'Model'],
      ['variant', 'Variant'],
      ['fuel_type', 'Fuel type'],
      ['vehicle_class', 'Vehicle class'],
      ['transmission', 'Transmission'],
      ['engine_cc', 'Engine capacity · cc'],
      ['seats', 'Seats'],
      ['max_power_bhp', 'Maximum power · bhp'],
      ['mileage_kmpl', 'Mileage · km/l'],
      ['owner_count', 'Owner count'],
    ];
    fields.forEach(([key, label]) => appendLookupFact(facts, label, specs[key]));
    appendLookupFact(facts, 'Registration date', dates.registration_date);
    appendLookupFact(facts, 'Fitness date', dates.fitness_date);
    appendLookupFact(facts, 'PUC date', dates.puc_date);
    appendLookupFact(facts, 'Insurance expiry', dates.insurance_expiry);
    card.append(facts);
    return card;
  }

  function renderLookupFastag(fastag, demo = false) {
    const status = demo ? 'available' : (fastag.status || 'unavailable');
    const card = lookupCard('FASTag Details', '02', lookupBadge(status));
    const body = node('div', 'card-content');
    if (status === 'available') {
      const facts = node('div', 'vehicle-facts');
      appendLookupFact(facts, 'Status', demo ? 'Available (Demo)' : 'Verified');
      appendLookupFact(facts, 'Issuing bank', fastag.issuing_bank);
      appendLookupFact(facts, 'Issue date', fastag.issue_date);
      appendLookupFact(facts, 'Vehicle class', fastag.vehicle_class);
      body.append(facts);
    } else {
      body.append(node('p', 'quiet-copy', 'Unable to verify'));
    }
    card.append(body);
    return card;
  }

  function renderLookupChallan(challan, demo = false) {
    const status = demo ? 'available' : (challan.status || 'unavailable');
    const card = lookupCard('Challan Details', '03', lookupBadge(status));
    const body = node('div', 'card-content');
    if (status === 'available') {
      if (demo || challan.records === 0) {
        body.append(node('p', 'quiet-copy', demo ? 'No challans found (Demo)' : 'No challans found'));
      } else {
        const facts = node('div', 'vehicle-facts');
        appendLookupFact(facts, 'Total challan records', challan.records);
        appendLookupFact(facts, 'Total amount', lookupAmount(challan.total_amount_inr));
        appendLookupFact(facts, 'Pending amount', lookupAmount(challan.pending_amount_inr));
        appendLookupFact(facts, 'Unpaid challan count', challan.unpaid_count);
        body.append(facts);
      }
    } else {
      body.append(node('p', 'quiet-copy', 'Unable to verify'));
    }
    card.append(body);
    return card;
  }

  function renderLookupResults(data, demo = false) {
    lookupResults.replaceChildren();
    if (!data || typeof data !== 'object') {
      lookupResults.append(node('p', 'quiet-copy', 'No vehicle information was returned.'));
      return;
    }
    if (demo) lookupResults.append(renderDemoBanner());
    const overall = data.status || 'unavailable';
    const [overallLabel, overallTone] = lookupStatusMeta(overall);
    const statusBar = node('div', 'lookup-statusline');
    const badge = node('span', 'result-status', overallLabel);
    if (overallTone) badge.dataset.tone = overallTone;
    statusBar.append(badge);
    if (data.registration_number) {
      statusBar.append(node('span', 'lookup-reg', `Registration: ${data.registration_number}`));
    }
    lookupResults.append(statusBar);

    const stack = node('div', 'lookup-grid');
    const specs = data.vehicle_specs || {};
    const dates = data.dates || {};
    stack.append(renderLookupVehicle(specs, data.registration_number, dates));
    stack.append(renderLookupFastag(data.fastag || {}, demo));
    stack.append(renderLookupChallan(data.challan || {}, demo));
    lookupResults.append(stack);
  }

  function renderDemoBanner() {
    const banner = node('div', 'lookup-demo-banner');
    banner.append(node('strong', '', 'DEMO DATA — NOT LIVE VERIFIED'));
    return banner;
  }

  lookupForm.addEventListener('submit', async event => {
    event.preventDefault();
    if (lookupInProgress) return;
    const registrationNumber = normalizeRegistration(lookupInput.value);
    lookupInput.value = registrationNumber;
    setLookupMessage('');
    if (!isSupportedRegistration(registrationNumber)) {
      setLookupMessage('Enter a valid Indian registration number, such as RJ14AB1234.');
      lookupInput.focus();
      return;
    }
    lookupInProgress = true;
    lookupButton.disabled = true;
    lookupButton.querySelector('span:first-child').textContent = 'Searching…';
    lookupResults.replaceChildren();
    lookupResults.append(node('p', 'quiet-copy lookup-loading', 'Looking up vehicle details…'));
    try {
      const data = await fetchVehicleLookup(registrationNumber);
      renderLookupResults(data);
    } catch (error) {
      setLookupMessage(error instanceof Error ? error.message : 'We could not complete the lookup.');
    } finally {
      lookupInProgress = false;
      lookupButton.disabled = false;
      lookupButton.querySelector('span:first-child').textContent = 'Search vehicle';
    }
  });

  const lookupDemoButton = $('lookup-demo');
  if (lookupDemoButton) {
    lookupDemoButton.addEventListener('click', () => {
      setLookupMessage('');
      renderLookupResults(LOOKUP_DEMO, true);
    });
  }

  const registrationDialog = $('registration-dialog');
  const registrationForm = $('registration-form');
  let registrationSubmissionInProgress = false;

  function showRegistrationDialog(prefill = '', warning = '') {
    $('manual-registration').value = prefill;
    setMessage($('registration-message'), warning);
    if (!registrationDialog.open) registrationDialog.showModal();
    document.body.classList.add('modal-open');
    $('manual-registration').focus({ preventScroll: true });
  }

  registrationDialog.addEventListener('cancel', event => event.preventDefault());

  $('registration-skip')?.addEventListener('click', async () => {
    if (registrationSubmissionInProgress) return;
    registrationDialog.close();
    document.body.classList.remove('modal-open');
    const id = assessmentId;
    const sequence = routeLoadSequence;
    if (sequence === routeLoadSequence) await navigate(`/report/${encodeURIComponent(id)}`);
  });

  registrationForm.addEventListener('submit', async event => {
    event.preventDefault();
    if (registrationSubmissionInProgress) return;
    const input = $('manual-registration');
    const registrationNumber = normalizeRegistration(input.value);
    input.value = registrationNumber;
    if (!isSupportedRegistration(registrationNumber)) {
      setMessage($('registration-message'), 'Enter a valid Indian registration number, such as RJ14AB1234.');
      input.focus();
      return;
    }

    const button = registrationForm.querySelector('[type="submit"]');
    registrationSubmissionInProgress = true;
    button.disabled = true;
    input.disabled = true;
    setMessage($('registration-message'), '');
    const id = assessmentId;
    const sequence = routeLoadSequence;
    try {
      await post(`/${encodeURIComponent(id)}/registration-number`, {
        json: { registration_number: registrationNumber },
      });
      registrationDialog.close();
      document.body.classList.remove('modal-open');
      showOverlay('Checking registration details');
      const workflow = await post(`/${encodeURIComponent(id)}/workflow`, {
        json: { image_ids: imageIds, ...(pricingVehicle ? { vehicle: pricingVehicle } : {}) },
        timeoutMs: 180_000,
      });
      if (sequence !== routeLoadSequence) return;
      latestWorkflow = workflow;
      workflowAssessmentId = id;
      if (workflow.stages?.report?.status !== 'available') {
        throw requestError('The registration was saved, but the report could not be refreshed. Try continuing again.', 502);
      }
      await closeOverlay({ complete: true, message: 'Your review is ready' });
      await navigate(`/report/${encodeURIComponent(id)}`);
    } catch (error) {
      if (sequence !== routeLoadSequence) return;
      if (!overlay.hidden) await closeOverlay({ message: 'We could not complete the registration check' });
      document.body.classList.remove('modal-open');
      showRegistrationDialog(registrationNumber);
      setMessage(
        $('registration-message'),
        error instanceof Error
          ? `${error.message} You can retry; your assessment and photos are kept.`
          : 'We could not complete the registration check. Please try again.',
      );
    } finally {
      registrationSubmissionInProgress = false;
      button.disabled = false;
      input.disabled = false;
    }
  });

  let skipNextHashChange = '';

  function navigate(path, options = {}) {
    const nextHash = `#${path}`;
    if (location.hash === nextHash) return loadRoute(options);
    skipNextHashChange = nextHash;
    location.hash = path;
    return loadRoute(options);
  }

  function handleHashChange() {
    if (location.hash === skipNextHashChange) {
      skipNextHashChange = '';
      return;
    }
    skipNextHashChange = '';
    loadRoute();
  }

  function openPricingEditor() {
    const pricing = latestWorkflow?.stages?.pricing || {};
    const missingFields = [
      ...(pricing.result?.missing_fields || []),
      ...(pricing.result?.invalid_fields || []),
    ];
    renderPricingFields([...new Set([
      ...missingFields,
      'transmission',
      'mileage_kmpl',
      'max_power_bhp',
    ])]);
    setMessage($('pricing-message'), '');
    $('pricing-form').hidden = false;
    $('edit-pricing-details').hidden = true;
    fieldsFocus();
  }
  function fieldsFocus() { $('pricing-fields').querySelector('input,select')?.focus({ preventScroll: true }); }
  $('edit-pricing-details').addEventListener('click', openPricingEditor);
  $('cancel-pricing').addEventListener('click', () => {
    $('pricing-form').hidden = true;
    $('edit-pricing-details').hidden = false;
    setMessage($('pricing-message'), '');
  });

  function readVehicleForm(targetForm) {
    const vehicle = {};
    const controls = targetForm.querySelectorAll('[name]');
    controls.forEach(control => {
      if (!Object.hasOwn(pricingFieldDefinitions, control.name) || !control.value) return;
      const value = control.type === 'number' ? Number(control.value) : control.value.trim();
      if (String(value) === control.dataset.originalValue) return;
      vehicle[control.name] = value;
    });
    return vehicle;
  }

  let pricingSubmissionInProgress = false;
  $('pricing-form').addEventListener('submit', async event => {
    event.preventDefault();
    const pricingForm = event.currentTarget;
    if (pricingSubmissionInProgress) return;
    if (!pricingForm.reportValidity()) {
      setMessage($('pricing-message'), 'Complete each required field with a valid value before continuing.');
      pricingForm.querySelector(':invalid')?.focus();
      return;
    }
    setMessage($('pricing-message'), '');
    const button = pricingForm.querySelector('[type="submit"]');
    pricingSubmissionInProgress = true;
    button.disabled = true;
    pricingForm.hidden = true;
    showOverlay('Preparing the price perspective');
    try {
      pricingVehicle = readVehicleForm(pricingForm);
      updateOverlay('Updating your inspection report');
      const workflow = await post(`/${encodeURIComponent(assessmentId)}/workflow`, {
        json: { image_ids: imageIds, vehicle: pricingVehicle },
        timeoutMs: 180_000,
      });
      latestWorkflow = workflow;
      workflowAssessmentId = assessmentId;
      const pricing = workflow.stages?.pricing || {};
      const reportStage = workflow.stages?.report || {};
      if (pricing.status === 'available' && reportStage.status === 'available') {
        await closeOverlay({ complete: true, message: 'Your updated review is ready' });
        await navigate(`/report/${encodeURIComponent(assessmentId)}`);
        return;
      }

      renderMarket(workflow);
      const missingFields = [
        ...(pricing.result?.missing_fields || []),
        ...(pricing.result?.invalid_fields || []),
      ];
      const editableMissingFields = missingFields.filter(name => pricingFieldDefinitions[name] && !pricingFieldDefinitions[name].readOnly);
      const unmappedMissingFields = missingFields.filter(name => !editableMissingFields.includes(name));
      if (editableMissingFields.length) renderPricingFields(editableMissingFields, { ...reportVehiclePrefill(), ...pricingVehicle });
      const codes = (pricing.errors || []).map(error => error.code);
      const missingLabels = missingFields.map(name => pricingFieldDefinitions[name]?.label || name);
      const unmappedLabels = unmappedMissingFields.map(name => pricingFieldDefinitions[name]?.label || name);
      const message = codes.includes('missing_vehicle_attributes')
        ? `Still needed: ${missingLabels.join(', ')}.${
          unmappedLabels.length
            ? ` These details cannot be corrected here: ${unmappedLabels.join(', ')}.`
            : ''
        }`
        : codes.includes('invalid_vehicle_attributes')
          ? `Correct these vehicle details before retrying: ${missingLabels.join(', ')}.${
            unmappedLabels.length
              ? ` These details cannot be corrected here: ${unmappedLabels.join(', ')}.`
              : ''
          }`
          : pricing.status === 'failed'
            ? 'The model could not prepare an estimate. Your other completed inspection results are preserved.'
            : reportStage.status !== 'available'
              ? 'The price step finished, but the saved report could not be refreshed. Please try again.'
              : 'A price estimate is still unavailable. No price has been added.';
      await closeOverlay({ message: 'The review was updated with available results' });
      pricingForm.hidden = false;
      $('edit-pricing-details').hidden = true;
      setMessage($('pricing-message'), message);
      fieldsFocus();
    } catch (error) {
      await closeOverlay({ message: 'The estimate could not be added' });
      pricingForm.hidden = false;
      $('edit-pricing-details').hidden = true;
      setMessage($('pricing-message'), error instanceof Error ? error.message : 'We could not complete the estimate. Check the details and try again.');
      $('pricing-message').focus();
    } finally {
      button.disabled = false;
      pricingSubmissionInProgress = false;
    }
  });

  let submissionInProgress = false;
  form.addEventListener('submit', async event => {
    event.preventDefault();
    if (submissionInProgress) return;
    setMessage($('form-message'), '');
    if (photos.length < 1 || photos.length > 10) {
      setMessage($('form-message'), 'Choose between 1 and 10 car photos to continue.');
      photoInput.focus();
      return;
    }
    const askingInput = $('asking-price');
    if (askingInput.value && !askingInput.checkValidity()) {
      setMessage($('form-message'), 'Enter a positive asking price up to ₹10 crore, or leave it blank.');
      askingInput.focus();
      return;
    }
    const invalidVehicleInput = [...form.querySelectorAll('[name]')].find(
      input => Object.hasOwn(pricingFieldDefinitions, input.name)
        && input.value
        && !input.checkValidity(),
    );
    if (invalidVehicleInput) {
      setMessage($('form-message'), `Enter a valid ${pricingFieldDefinitions[invalidVehicleInput.name].label.toLowerCase()}, or leave it blank.`);
      invalidVehicleInput.focus();
      return;
    }

    sampleReportActive = false;
    submissionInProgress = true;
    pricingVehicle = readVehicleForm(form);
    setBusy(true);
    showOverlay('Preparing your inspection');
    let uploadCount = 0;
    try {
      const assessmentBody = {};
      const registration = $('registration-number').value;
      const askingPrice = $('asking-price').value;
      if (askingPrice) assessmentBody.asking_price_inr = Number(askingPrice);
      const assessment = await post('', { json: assessmentBody });
      assessmentId = assessment.id;

      const uploaded = [];
      let ocrSelectionIndex = -1;
      for (let i = 0; i < photos.length; i += 1) {
        updateOverlay(`Adding photo ${i + 1} of ${photos.length}`);
        const selectedCategory = photoCategories[i] || '';
        const image = await post(`/${assessmentId}/images`, { file: photos[i], imageType: selectedCategory });
        if (selectedCategory && image.image_type !== selectedCategory) {
          throw new Error(`Photo ${i + 1} category could not be saved. Please try uploading it again.`);
        }
        if (selectedCategory && image.damage_eligible !== (['vehicle_exterior', 'vehicle_interior', 'damage_closeup'].includes(selectedCategory))) {
          throw new Error(`Photo ${i + 1} eligibility did not match its selected category. Please retry this inspection.`);
        }
        uploaded.push(image);
        uploadCount += 1;
        // Reuse the upload-time selection as the OCR target: the photo the
        // user tagged as a registration plate, otherwise the first uploaded
        // image. This avoids asking the user to re-select a photo later.
        if (ocrSelectionIndex === -1 && (selectedCategory === 'registration_plate' || (ocrSelectionIndex === -1 && i === 0 && selectedCategory !== 'document'))) {
          ocrSelectionIndex = i;
        }
      }
      imageIds = uploaded.map(image => image.id);
      autoOcrImageId = ocrSelectionIndex >= 0 ? uploaded[ocrSelectionIndex].id : (imageIds.length ? imageIds[0] : null);
      await navigate(`/inspection/${encodeURIComponent(assessmentId)}`, {
        imageIds,
        ocrImageId: autoOcrImageId,
        vehicle: pricingVehicle,
        registrationPrefill: registration,
      });
    } catch (error) {
      const context = assessmentId
        ? `Your review was started${uploadCount ? ` and ${uploadCount} photo${uploadCount === 1 ? '' : 's'} uploaded` : ''}, but it could not be completed. `
        : '';
      await closeOverlay({ message: 'We could not finish this request' });
      setMessage($('form-message'), `${context}${error instanceof Error ? error.message : 'Please try again.'}`);
      if (assessmentId && uploadCount) {
        const resume = node('a', 'inline-resume', 'Continue this review');
        resume.href = `#/inspection/${encodeURIComponent(assessmentId)}`;
        $('form-message').append(document.createTextNode(' '), resume);
      }
      $('form-message').focus();
    } finally {
      setBusy(false);
      submissionInProgress = false;
    }
  });

  $('new-inspection').addEventListener('click', () => {
    photos = [];
    photoCategories = [];
    previewUrls.forEach(url => URL.revokeObjectURL(url));
    previewUrls = [];
    imageIds = [];
    assessmentId = null;
    latestWorkflow = null;
    workflowAssessmentId = null;
    pricingVehicle = null;
    sampleReportActive = false;
    form.reset();
    updatePhotoPreview();
    $('report-load-note').hidden = true;
    $('pricing-form').reset();
    $('pricing-form').hidden = true;
    $('edit-pricing-details').hidden = false;
    $('pricing-message').hidden = true;
    setMessage($('form-message'), '');
    navigate('/inspect').then(() => $('registration-number').focus({ preventScroll: true }));
  });
  window.addEventListener('hashchange', handleHashChange);
  loadRoute();
})();
