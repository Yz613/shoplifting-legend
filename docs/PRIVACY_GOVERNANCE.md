# Retail Privacy Governance Policy

## 1. Purpose and Scope
This policy establishes the privacy governance baseline for pilot and production retail deployments of **ShopliftGuard AI**. It defines data-handling rules, retention defaults, storefront signage requirements, technical safeguards, and compliance responsibilities under **GDPR**, **CCPA/CPRA**, and biometric privacy statutes including **Illinois BIPA**.

---

## 2. Data Inventory and Minimization
ShopliftGuard AI processes store camera feeds strictly for real-time loss prevention and incident review.

| Data Category | Storage Location | Contains Raw Video / Images? | Contains Biometric Templates? |
|---|---|---|---|
| Live MJPEG Stream (`/video_feed`) & Browser Webcam (`/ws/stream`) | Ephemeral in-memory only | Transient frames only (not persisted) | **No** |
| Rolling Session Recordings (`/recordings/*.mp4`) | Local server storage (`backend/recordings/`) | Yes | **No** |
| Incident Alert Clips (`/alerts/*.mp4`) | Local storage (`backend/alerts/`) or configured Supabase bucket | Yes (6-second event clips) | **No** |
| Offline Training / Hard-Case Frames (`scripts/*.py`) | Local ML workspace | Yes — **face-blurred by default** (`redacted=true`) | **No** |
| Media Access Audit Logs (`backend/audit_logs.db`) | SQLite audit database | **No** (metadata only) | **No** |

**Strict Guardrail**: Audit logs record only operator identity (`operator_email`), UTC timestamp, action type, resource path, client IP, export reason, optional case reference, and policy confirmation. Audit logs must **never** store raw video frames or shopper biometric identifiers.

---

## 3. Retention Defaults and Deletion Schedule
Store operators must enforce the following default retention ceilings unless a documented legal hold applies:

| Artifact | Default Retention | Deletion Mechanism |
|---|---|---|
| Live streams (`/video_feed`, `/ws/stream`) | **0 seconds** (ephemeral) | Discarded immediately after inference |
| Rolling recordings (`backend/recordings/`) | **7 days** (pilot) / **max 30 days** (production) | Scheduled local purge job |
| Unconfirmed / false-positive alert clips | **14 days** | Automated purge or operator archive cleanup |
| Confirmed incident clips | **30–90 days** (or duration of active investigation / legal hold) | Purge upon case closure |
| Offline ML training exports | **180 days** (redacted frames only) | Manual review and purge when model cycle completes |
| Media access audit logs (`audit_logs.db`) | **365 days minimum** | Archived read-only for compliance audits |

---

## 4. Storefront Signage and Transparency Guidance
Before enabling ShopliftGuard AI in any retail location, the store operator (Data Controller) must display clear, durable notice signage at all public entrances and near monitored high-value aisles:

1. **Visibility**: Placed at eye level at every store entrance before shoppers enter monitored camera zones.
2. **Required Disclosures**:
   - Clear statement that automated video analytics are active for store security and loss prevention.
   - Confirmation that the system analyzes body-motion kinematics and does **not** perform facial recognition or biometric identification.
   - Identity of the retail operator (Data Controller) and a privacy contact email/URL (for data subject requests under GDPR/CCPA).
   - Link or reference to the retailer's full privacy notice and retention schedule.

---

## 5. Regulatory Compliance Responsibilities

### 5.1 GDPR (EU / UK General Data Protection Regulation)
- **Lawful Basis (Art. 6(1)(f))**: Store operators rely on *Legitimate Interest* (theft prevention and store safety) and must complete a **Legitimate Interest Assessment (LIA)** and **Data Protection Impact Assessment (DPIA, Art. 35)** prior to pilot launch.
- **Data Minimization & Storage Limitation (Art. 5)**: Enforced via short retention defaults, non-biometric pose kinematics, and default face blurring in offline training exports.
- **Transparency (Art. 13)**: Satisfied via storefront signage and public privacy notice.
- **Data Subject Rights (Art. 15–17)**: Retailers must maintain an intake workflow to locate and erase or provide redacted copies of footage within 30 days when a valid request is received.
- **Security of Processing (Art. 32)**: Enforced via Google OAuth authentication, `Cache-Control: private, no-store` on media responses, server-managed egress allowlists, and tamper-evident media access audit logging.

### 5.2 CCPA / CPRA (California Consumer Privacy Act)
- **Notice at Collection**: Storefront signage and the retailer privacy policy must disclose the collection of in-store video footage, the loss-prevention purpose, and retention periods.
- **Purpose Limitation & No Sale/Sharing**: Shopper video and derived clips must **never** be sold, shared for cross-context behavioral advertising, or routed to unapproved third-party endpoints.
- **Consumer Rights (Know / Delete)**: Retailers must honor verified consumer requests to know what categories of data are collected and to delete non-exempt recordings where legally required, subject to statutory fraud/security exceptions.
- **Service Provider Contracts**: When using remote GPU inference hosts or cloud storage, retailers must execute written Data Processing / Service Provider agreements with approved host operators before adding them to `ALLOWED_REMOTE_API_HOSTS`.

### 5.3 BIPA and State Biometric Privacy Laws (Illinois BIPA, Texas CUBI, Washington)
- **No Biometric Identifier Collection**: ShopliftGuard AI's detection and kinematic scoring pipeline uses generic person bounding boxes and coarse pose keypoints (shoulders, elbows, wrists, hips) to detect concealment behavior. It does **not** perform facial recognition, face geometry extraction, voiceprinting, or persistent cross-visit shopper identification.
- **Prohibition on Biometric Extensions**: Enabling facial recognition or biometric re-identification is strictly prohibited under this baseline policy unless the retailer separately obtains written informed consent and publishes a BIPA-compliant biometric retention schedule.
- **Offline Training Data Redaction**: All offline frame extraction scripts (`scripts/extract_labeling_frames.py` and `scripts/export_hard_cases.py`) automatically blur detected faces by default and record `redacted=true` in output CSV manifests so human labelers and training pipelines do not receive unredacted shopper faces.

---

## 6. Technical Controls Implemented in ShopliftGuard AI
1. **Server-Managed Egress Allowlist (`ALLOWED_REMOTE_API_HOSTS`)**: The dashboard rejects remote API/WebSocket hosts outside the server-configured allowlist and displays an explicit data-egress warning before connecting to any approved remote GPU endpoint.
2. **Strict Default Content-Security-Policy**: Wildcard tunnel hosts (`https://*.loca.lt`, `wss://*.loca.lt`) are excluded from the default CSP unless `ALLOW_DEV_TUNNEL_HOSTS=true` is explicitly set for local development.
3. **Comprehensive Media Audit Trail**: Every authenticated request to `/video_feed`, `/recordings/{filename}`, `/alerts/{filename}`, `/ws/stream`, and `/api/media/export` writes an immutable metadata record to `audit_logs.db`.
4. **Fail-Closed Audited Clip Export**: Downloading any incident clip requires selecting a structured export reason and confirming policy compliance. If the audit write fails, the server blocks the download (`HTTP 500`).
5. **Non-Cached Media Delivery**: `/alerts/{filename}`, `/recordings/{filename}`, `/video_feed`, and `/api/media/export` return `Cache-Control: private, no-store` to prevent shared proxy or browser disk caching of shopper video.
6. **Supervisor Audit Log Review**: Authorized managers can inspect, filter (by operator or action), and export CSV compliance reports directly from the read-only **Audit Log** dashboard view.
7. **Default Offline Face Redaction**: `scripts/extract_labeling_frames.py` and `scripts/export_hard_cases.py` blur detected faces by default and stamp `redacted=true` in output CSV manifests.

---

## 7. Pilot Store Sign-Off Checklist
Before launching a retail pilot store, confirm each item:
- [ ] `ALLOWED_REMOTE_API_HOSTS` is explicitly configured and `ALLOW_DEV_TUNNEL_HOSTS=false`.
- [ ] `AUDIT_DB_PATH` is stored on persistent, access-controlled storage with daily backups.
- [ ] Storefront privacy signage is installed at all public entrances.
- [ ] DPIA / LIA (GDPR) and Notice at Collection (CCPA) are approved by legal/privacy counsel.
- [ ] Loss prevention operators are trained on the Audited Clip Export workflow and retention limits.
- [ ] Automated recording purge job is scheduled to enforce the configured retention ceiling.
