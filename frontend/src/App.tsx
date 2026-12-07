import React, { useCallback, useEffect, useState } from "react";
import { Capacitor } from "@capacitor/core";
import { Geolocation } from "@capacitor/geolocation";
import {
  Activity,
  Camera,
  CheckCircle2,
  CloudOff,
  Cpu,
  Download,
  Eye,
  FileText,
  MapPin,
  RefreshCw,
  Server,
  ShieldAlert,
  Upload,
  UserPlus,
  Users,
} from "lucide-react";
import {
  checkServerHealth,
  createPatient,
  createScreening,
  downloadAnalyticsCsv,
  downloadScreeningPdf,
  fetchAnalyticsSummary,
  fetchGeoAnalytics,
  fetchModelAgreement,
  fetchModels,
  fetchProtectedBlobUrl,
  getApiBaseUrl,
  getEngineMode,
  getPatientTrends,
  getSamplePreviewUrl,
  initApiBaseUrl,
  listPatients,
  listSamples,
  listScreenings,
  login,
  setAuthToken,
  setEngineConfig,
  submitReview,
  type AppEngineMode,
} from "./api/client";
import { CameraCaptureModal } from "./components/CameraCaptureModal";
import { GeoMap } from "./components/GeoMap";
import { HbTrendChart } from "./components/HbTrendChart";
import { ManualRoiSelector } from "./components/ManualRoiSelector";
import type {
  AnalyticsSummary,
  GeoFacilityPoint,
  ModelAgreementData,
  ModelVersionRecord,
  PatientRecord,
  SamplePresetItem,
  ScreeningResult,
  TrendPoint,
  UserProfile,
} from "./types/api";
import {
  enqueueOfflineScreening,
  listOfflineQueue,
  removeOfflineItem,
  type QueuedScreeningItem,
} from "./utils/offlineQueue";

type TabId = "screen" | "trends" | "supervisor" | "models";

function ProtectedImage({
  url,
  alt,
  className,
}: {
  url: string | null | undefined;
  alt: string;
  className?: string;
}): React.ReactElement | null {
  const [blobUrl, setBlobUrl] = useState<string>("");

  useEffect(() => {
    let revoked = false;
    let current = "";
    if (!url) {
      setBlobUrl("");
      return;
    }
    if (url.startsWith("data:") || url.startsWith("/samples/")) {
      setBlobUrl(url);
      return;
    }
    fetchProtectedBlobUrl(url)
      .then((objUrl) => {
        if (revoked) {
          if (objUrl.startsWith("blob:")) URL.revokeObjectURL(objUrl);
          return;
        }
        current = objUrl;
        setBlobUrl(objUrl);
      })
      .catch(() => {
        if (!revoked) setBlobUrl("");
      });
    return () => {
      revoked = true;
      if (current && current.startsWith("blob:")) URL.revokeObjectURL(current);
    };
  }, [url]);

  if (!url || !blobUrl) return null;
  return <img src={blobUrl} alt={alt} className={className} />;
}

export function App(): React.ReactElement {
  const [engineMode, setEngineMode] = useState<AppEngineMode>(getEngineMode());
  const [apiUrlInput, setApiUrlInput] = useState("");
  const [showServerModal, setShowServerModal] = useState(false);
  const [serverStatus, setServerStatus] = useState<"unknown" | "ok" | "offline">("unknown");

  const [user, setUser] = useState<UserProfile | null>(null);
  const [email, setEmail] = useState("asha@hemolens.in");
  const [password, setPassword] = useState("asha123");
  const [authError, setAuthError] = useState("");
  const [loadingAuth, setLoadingAuth] = useState(false);

  const [activeTab, setActiveTab] = useState<TabId>("screen");
  const [patients, setPatients] = useState<PatientRecord[]>([]);
  const [selectedPatientId, setSelectedPatientId] = useState("");
  const [showNewPatient, setShowNewPatient] = useState(false);

  // New Patient Form
  const [npName, setNpName] = useState("");
  const [npAge, setNpAge] = useState("24");
  const [npSex, setNpSex] = useState<"F" | "M" | "O">("F");
  const [npPreg, setNpPreg] = useState(false);
  const [npTri, setNpTri] = useState("2");
  const [npVillage, setNpVillage] = useState("Sanwer");
  const [npConsent, setNpConsent] = useState(true);

  // Screening input
  const [samples, setSamples] = useState<SamplePresetItem[]>([]);
  const [selectedPreset, setSelectedPreset] = useState("clinical_anemic");
  const [capturedDataUrl, setCapturedDataUrl] = useState<string | null>(null);
  const [manualBbox, setManualBbox] = useState<[number, number, number, number] | null>(null);
  const [showCamera, setShowCamera] = useState(false);
  const [busyScreen, setBusyScreen] = useState(false);
  const [screenError, setScreenError] = useState("");
  const [latestResult, setLatestResult] = useState<ScreeningResult | null>(null);

  // Offline Queue
  const [offlineQueue, setOfflineQueue] = useState<QueuedScreeningItem[]>([]);
  const [syncMsg, setSyncMsg] = useState("");

  // Trends tab
  const [trends, setTrends] = useState<TrendPoint[]>([]);
  const [patientScreenings, setPatientScreenings] = useState<ScreeningResult[]>([]);

  // Supervisor tab
  const [summary, setSummary] = useState<AnalyticsSummary | null>(null);
  const [geoPoints, setGeoPoints] = useState<GeoFacilityPoint[]>([]);
  const [agreement, setAgreement] = useState<ModelAgreementData | null>(null);
  const [allScreenings, setAllScreenings] = useState<ScreeningResult[]>([]);
  const [reviewTargetId, setReviewTargetId] = useState("");
  const [reviewDecision, setReviewDecision] = useState<"agree" | "disagree" | "refer">("agree");
  const [reviewLabHb, setReviewLabHb] = useState("");
  const [reviewRemark, setReviewRemark] = useState("");
  const [reviewMsg, setReviewMsg] = useState("");

  // Models tab
  const [models, setModels] = useState<ModelVersionRecord[]>([]);

  const refreshQueue = useCallback(async () => {
    try {
      const q = await listOfflineQueue();
      setOfflineQueue(q);
    } catch {
      // Ignore if IndexedDB blocked
    }
  }, []);

  const pingHealth = useCallback(async () => {
    try {
      await checkServerHealth();
      setServerStatus("ok");
    } catch {
      setServerStatus("offline");
    }
  }, []);

  useEffect(() => {
    initApiBaseUrl().then(({ apiBase, mode }) => {
      setApiUrlInput(apiBase);
      setEngineMode(mode);
      void pingHealth();
    });
    void refreshQueue();
  }, [pingHealth, refreshQueue]);

  const loadWorkspaceData = useCallback(async (profile: UserProfile) => {
    const [pts, smps] = await Promise.all([listPatients(), listSamples()]);
    setPatients(pts);
    setSamples(smps);
    if (pts.length > 0) {
      setSelectedPatientId((prev) => prev || pts[0].id);
    }
    if (profile.role === "supervisor" || profile.role === "admin") {
      const [sum, geo, agr, scrList, mdl] = await Promise.all([
        fetchAnalyticsSummary(),
        fetchGeoAnalytics(),
        fetchModelAgreement(),
        listScreenings(),
        fetchModels(),
      ]);
      setSummary(sum);
      setGeoPoints(geo.items);
      setAgreement(agr);
      setAllScreenings(scrList);
      setModels(mdl.items);
      if (scrList.length > 0) {
        setReviewTargetId(scrList[0].screening_id);
      }
    } else {
      const mdl = await fetchModels();
      setModels(mdl.items);
    }
  }, []);

  useEffect(() => {
    if (!user || !selectedPatientId) return;
    getPatientTrends(selectedPatientId)
      .then((res) => setTrends(res.points))
      .catch(() => setTrends([]));
    listScreenings()
      .then((items) => setPatientScreenings(items.filter((i) => i.patient_id === selectedPatientId)))
      .catch(() => setPatientScreenings([]));
  }, [user, selectedPatientId, latestResult]);

  async function handleLogin(e: React.FormEvent): Promise<void> {
    e.preventDefault();
    setAuthError("");
    setLoadingAuth(true);
    try {
      const res = await login(email, password);
      setUser(res.user);
      setServerStatus("ok");
      await loadWorkspaceData(res.user);
      if (res.user.role === "supervisor") setActiveTab("supervisor");
      else if (res.user.role === "admin") setActiveTab("models");
      else setActiveTab("screen");
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Sign in failed.");
    } finally {
      setLoadingAuth(false);
    }
  }

  async function handleCreatePatient(e: React.FormEvent): Promise<void> {
    e.preventDefault();
    if (!npConsent) {
      setScreenError("Patient informed consent must be verified before registration.");
      return;
    }
    setScreenError("");
    try {
      const created = await createPatient({
        display_name: npName || undefined,
        age_years: Number(npAge),
        sex: npSex,
        is_pregnant: npSex === "F" && npPreg,
        trimester: npSex === "F" && npPreg ? Number(npTri) : null,
        village: npVillage,
        consent: npConsent,
      });
      setPatients((prev) => [created, ...prev]);
      setSelectedPatientId(created.id);
      setShowNewPatient(false);
      setNpName("");
    } catch (err) {
      setScreenError(err instanceof Error ? err.message : "Failed to register patient.");
    }
  }

  async function getCurrentCoords(): Promise<{ lat?: number; lon?: number }> {
    try {
      if (Capacitor.isNativePlatform()) {
        const pos = await Geolocation.getCurrentPosition({ timeout: 3000 });
        return { lat: pos.coords.latitude, lon: pos.coords.longitude };
      }
      if ("geolocation" in navigator) {
        return await new Promise((resolve) => {
          navigator.geolocation.getCurrentPosition(
            (p) => resolve({ lat: p.coords.latitude, lon: p.coords.longitude }),
            () => resolve({}),
            { timeout: 2500 }
          );
        });
      }
    } catch {
      // Optional GPS fallback
    }
    return {};
  }

  async function handleRunScreening(): Promise<void> {
    if (!selectedPatientId) {
      setScreenError("Select or register a patient first.");
      return;
    }
    setBusyScreen(true);
    setScreenError("");
    const coords = await getCurrentCoords();
    const payload: Parameters<typeof createScreening>[0] = {
      patient_id: selectedPatientId,
      image_base64: capturedDataUrl ?? undefined,
      sample_preset: capturedDataUrl ? undefined : selectedPreset,
      manual_bbox: manualBbox ?? undefined,
      ...coords,
      captured_at: new Date().toISOString(),
    };

    try {
      const res = await createScreening(payload);
      setLatestResult(res);
      setServerStatus("ok");
      if (user) void loadWorkspaceData(user);
    } catch (err) {
      const typed = err as Error & { status?: number; payload?: { status?: string; reasons?: string[]; quality?: { reasons?: string[] } } };
      if (typed.status === 422 && typed.payload) {
        const reasons = typed.payload.reasons || typed.payload.quality?.reasons || [];
        setScreenError(`Image Quality Check Rejected: ${reasons.join(", ") || typed.message}`);
      } else if (!navigator.onLine || typed.message.includes("Failed to fetch")) {
        const pat = patients.find((p) => p.id === selectedPatientId);
        await enqueueOfflineScreening({
          id: `off-${Date.now()}`,
          patient_id: selectedPatientId,
          patient_label: pat ? `${pat.patient_code} (${pat.village})` : selectedPatientId,
          image_base64: payload.image_base64,
          sample_preset: payload.sample_preset,
          manual_bbox: payload.manual_bbox,
          lat: payload.lat,
          lon: payload.lon,
          captured_at: payload.captured_at ?? new Date().toISOString(),
        });
        await refreshQueue();
        setServerStatus("offline");
        setScreenError("Server unreachable — screening safely queued in IndexedDB for sync.");
      } else {
        setScreenError(typed.message || "Screening failed.");
      }
    } finally {
      setBusyScreen(false);
    }
  }

  async function handleSyncQueue(): Promise<void> {
    if (offlineQueue.length === 0) return;
    setSyncMsg("Syncing offline captures...");
    let synced = 0;
    for (const item of offlineQueue) {
      try {
        await createScreening({
          patient_id: item.patient_id,
          image_base64: item.image_base64,
          sample_preset: item.sample_preset,
          manual_bbox: item.manual_bbox,
          lat: item.lat,
          lon: item.lon,
          captured_at: item.captured_at,
        });
        await removeOfflineItem(item.id);
        synced += 1;
      } catch {
        // Leave remaining queued items intact
      }
    }
    await refreshQueue();
    setSyncMsg(`Synced ${synced} queued screening(s).`);
    if (user && synced > 0) void loadWorkspaceData(user);
  }

  async function handleFileUpload(e: React.ChangeEvent<HTMLInputElement>): Promise<void> {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") {
        setCapturedDataUrl(reader.result);
        setManualBbox(null);
      }
    };
    reader.readAsDataURL(file);
  }

  async function handleDownloadPdf(pdfUrl: string, screeningId: string): Promise<void> {
    try {
      await downloadScreeningPdf(pdfUrl, screeningId);
    } catch (err) {
      setScreenError(err instanceof Error ? err.message : "Could not download PDF.");
    }
  }

  async function handleDownloadCsv(): Promise<void> {
    await downloadAnalyticsCsv();
  }

  async function handleSubmitReview(e: React.FormEvent): Promise<void> {
    e.preventDefault();
    if (!reviewTargetId) return;
    setReviewMsg("");
    try {
      await submitReview(reviewTargetId, {
        decision: reviewDecision,
        lab_hb: reviewLabHb ? Number(reviewLabHb) : null,
        remark: reviewRemark,
      });
      setReviewMsg("Clinical CBC verification saved and synced to Agreement Metrics.");
      setReviewLabHb("");
      setReviewRemark("");
      if (user) void loadWorkspaceData(user);
    } catch (err) {
      setReviewMsg(err instanceof Error ? err.message : "Review failed.");
    }
  }

  const previewImgSrc = capturedDataUrl || getSamplePreviewUrl(selectedPreset);
  const activeModel = models.find((m) => m.is_active) || models[0];
  const selectedPatient = patients.find((p) => p.id === selectedPatientId);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand-group">
          <div className="brand-logo"><Eye size={20} /></div>
          <div>
            <div className="brand-title">OcuSense <span className="brand-sub">(HemoLens)</span></div>
            <div className="brand-tagline">AI Conjunctiva Anaemia Screening &bull; SDG 3</div>
          </div>
        </div>
        <div className="topbar-actions">
          <button
            type="button"
            className={`pill-btn ${serverStatus === "ok" ? "pill-ok" : "pill-warn"}`}
            onClick={() => setShowServerModal(true)}
            title="Switch On-Device AI / Remote Server"
          >
            <Server size={14} />
            <span>
              {engineMode === "standalone"
                ? "On-Device AI (Standalone)"
                : getApiBaseUrl() || "Remote Server API"}
            </span>
          </button>
          {offlineQueue.length > 0 && (
            <button type="button" className="pill-btn pill-queue" onClick={() => void handleSyncQueue()}>
              <CloudOff size={14} /> Queue ({offlineQueue.length})
            </button>
          )}
          {user && (
            <button
              type="button"
              className="btn-secondary btn-sm"
              onClick={() => {
                setUser(null);
                setAuthToken(null);
                setLatestResult(null);
              }}
            >
              Sign Out ({user.role.toUpperCase()})
            </button>
          )}
        </div>
      </header>

      {showServerModal && (
        <div className="modal-backdrop">
          <div className="modal-card">
            <h3><Server size={18} /> AI Engine &amp; Server Mode</h3>
            <p className="hint-text">
              <strong>Standalone On-Device Mode</strong> runs the trained OcuSense v1.0.0 HGB + CNN model, WHO 2024 triage, and PDF reports directly inside your phone with zero laptop or internet required.
            </p>
            <div className="quick-roles">
              <button
                type="button"
                className={engineMode === "standalone" ? "btn-primary btn-sm" : "btn-secondary btn-sm"}
                onClick={() => setEngineMode("standalone")}
              >
                On-Device AI (No Laptop)
              </button>
              <button
                type="button"
                className={engineMode === "remote" ? "btn-primary btn-sm" : "btn-secondary btn-sm"}
                onClick={() => setEngineMode("remote")}
              >
                Remote FastAPI Server
              </button>
            </div>
            {engineMode === "remote" && (
              <label>
                Remote FastAPI URL (optional, leave blank on localhost)
                <input
                  type="url"
                  className="text-input"
                  placeholder="http://192.168.1.42:8000"
                  value={apiUrlInput}
                  onChange={(e) => setApiUrlInput(e.target.value)}
                />
              </label>
            )}
            <div className="modal-actions">
              <button type="button" className="btn-secondary" onClick={() => setShowServerModal(false)}>
                Close
              </button>
              <button
                type="button"
                className="btn-primary"
                onClick={async () => {
                  const cfg = await setEngineConfig(engineMode, apiUrlInput);
                  setEngineMode(cfg.mode);
                  await pingHealth();
                  if (user) void loadWorkspaceData(user);
                  setShowServerModal(false);
                }}
              >
                Save Mode
              </button>
            </div>
          </div>
        </div>
      )}

      {!user ? (
        <main className="login-container">
          <div className="card login-card">
            <div className="login-hero">
              <h1>Non-Invasive Haemoglobin Screening</h1>
              <p>
                Smartphone palpebral conjunctiva imaging with CompactUNet ROI segmentation,
                HistGradientBoosting + CNN ensemble estimation, and WHO 2024 conformal triage.
              </p>
            </div>
            <div className="quick-roles">
              <button
                type="button"
                className="role-chip"
                onClick={() => { setEmail("asha@hemolens.in"); setPassword("asha123"); }}
              >
                <Users size={15} /> ASHA Worker
              </button>
              <button
                type="button"
                className="role-chip"
                onClick={() => { setEmail("doctor@hemolens.in"); setPassword("doctor123"); }}
              >
                <Activity size={15} /> District MO / Supervisor
              </button>
              <button
                type="button"
                className="role-chip"
                onClick={() => { setEmail("admin@hemolens.in"); setPassword("admin123"); }}
              >
                <Cpu size={15} /> Admin &amp; Model Card
              </button>
            </div>
            <form onSubmit={handleLogin} className="stack-form">
              <label>
                Email / Phone
                <input className="text-input" value={email} onChange={(e) => setEmail(e.target.value)} required />
              </label>
              <label>
                Password
                <input className="text-input" type="password" value={password} onChange={(e) => setPassword(e.target.value)} required />
              </label>
              {authError && <div className="alert-error">{authError}</div>}
              <button type="submit" className="btn-primary" disabled={loadingAuth}>
                {loadingAuth ? "Authenticating..." : "Sign In to OcuSense"}
              </button>
            </form>
            <div className="disclaimer-banner">
              <ShieldAlert size={16} />
              <span>Decision-support screening tool only. Confirm positive or borderline screens with a laboratory CBC blood test.</span>
            </div>
          </div>
        </main>
      ) : (
        <main className="workspace">
          <nav className="nav-tabs">
            <button type="button" className={activeTab === "screen" ? "tab-active" : ""} onClick={() => setActiveTab("screen")}>
              <Camera size={16} /> Field Screening
            </button>
            <button type="button" className={activeTab === "trends" ? "tab-active" : ""} onClick={() => setActiveTab("trends")}>
              <Activity size={16} /> Patient Trends
            </button>
            {(user.role === "supervisor" || user.role === "admin") && (
              <button type="button" className={activeTab === "supervisor" ? "tab-active" : ""} onClick={() => setActiveTab("supervisor")}>
                <MapPin size={16} /> Supervisor &amp; GIS
              </button>
            )}
            <button type="button" className={activeTab === "models" ? "tab-active" : ""} onClick={() => setActiveTab("models")}>
              <Cpu size={16} /> Model Card
            </button>
          </nav>

          {syncMsg && <div className="alert-info">{syncMsg}</div>}

          {activeTab === "screen" && (
            <div className="grid-two">
              <section className="card">
                <div className="card-head">
                  <h2>1. Patient &amp; Eye Capture</h2>
                  <button type="button" className="btn-secondary btn-sm" onClick={() => setShowNewPatient((v) => !v)}>
                    <UserPlus size={14} /> {showNewPatient ? "Close" : "New Patient"}
                  </button>
                </div>

                {showNewPatient ? (
                  <form onSubmit={handleCreatePatient} className="stack-form sub-panel">
                    <div className="form-row">
                      <label>
                        Display Name (Optional)
                        <input className="text-input" value={npName} onChange={(e) => setNpName(e.target.value)} placeholder="Minimal PII recommended" />
                      </label>
                      <label>
                        Village / Block
                        <input className="text-input" value={npVillage} onChange={(e) => setNpVillage(e.target.value)} required />
                      </label>
                    </div>
                    <div className="form-row">
                      <label>
                        Age (Years)
                        <input className="text-input" type="number" step="0.5" min="0.5" max="120" value={npAge} onChange={(e) => setNpAge(e.target.value)} required />
                      </label>
                      <label>
                        Sex
                        <select className="text-input" value={npSex} onChange={(e) => setNpSex(e.target.value as "F" | "M" | "O")}>
                          <option value="F">Female</option>
                          <option value="M">Male</option>
                          <option value="O">Other</option>
                        </select>
                      </label>
                    </div>
                    {npSex === "F" && (
                      <div className="form-row">
                        <label className="checkbox-row">
                          <input type="checkbox" checked={npPreg} onChange={(e) => setNpPreg(e.target.checked)} />
                          Pregnant Patient (WHO Trimester Cutoffs)
                        </label>
                        {npPreg && (
                          <label>
                            Trimester
                            <select className="text-input" value={npTri} onChange={(e) => setNpTri(e.target.value)}>
                              <option value="1">1st Trimester (&gt;= 11.0)</option>
                              <option value="2">2nd Trimester (&gt;= 10.5)</option>
                              <option value="3">3rd Trimester (&gt;= 11.0)</option>
                            </select>
                          </label>
                        )}
                      </div>
                    )}
                    <label className="checkbox-row">
                      <input type="checkbox" checked={npConsent} onChange={(e) => setNpConsent(e.target.checked)} />
                      Informed verbal/written consent obtained for eye screening
                    </label>
                    <button type="submit" className="btn-primary">Register &amp; Select Patient</button>
                  </form>
                ) : (
                  <label>
                    Select Patient ({patients.length})
                    <select className="text-input" value={selectedPatientId} onChange={(e) => setSelectedPatientId(e.target.value)}>
                      {patients.map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.patient_code} — {p.display_name || "Anon"} ({p.age_years}y {p.sex}, {p.village})
                        </option>
                      ))}
                    </select>
                  </label>
                )}

                <div className="capture-controls">
                  <button type="button" className="btn-primary" onClick={() => setShowCamera(true)}>
                    <Camera size={16} /> Live Eyelid Camera
                  </button>
                  <label className="btn-secondary file-btn">
                    <Upload size={16} /> Upload Eye Photo
                    <input type="file" accept="image/*" hidden onChange={handleFileUpload} />
                  </label>
                  {capturedDataUrl && (
                    <button
                      type="button"
                      className="btn-link"
                      onClick={() => {
                        setCapturedDataUrl(null);
                        setManualBbox(null);
                      }}
                    >
                      Clear Photo
                    </button>
                  )}
                </div>

                {!capturedDataUrl && (
                  <label>
                    Or Test with Held-Out Clinical Dataset / Synthetic QA Sample
                    <select className="text-input" value={selectedPreset} onChange={(e) => { setSelectedPreset(e.target.value); setManualBbox(null); }}>
                      {samples.map((s) => (
                        <option key={s.preset} value={s.preset}>
                          [{s.kind === "clinical" ? "REAL TEST DATA" : "QA PRESET"}] {s.title}
                        </option>
                      ))}
                    </select>
                  </label>
                )}

                <ManualRoiSelector
                  imageSrc={previewImgSrc}
                  manualBbox={manualBbox}
                  onChangeBbox={setManualBbox}
                />

                {screenError && <div className="alert-error">{screenError}</div>}

                <button
                  type="button"
                  className="btn-primary btn-lg"
                  disabled={busyScreen}
                  onClick={() => void handleRunScreening()}
                >
                  {busyScreen ? "Running U-Net + Ensemble..." : "Analyze Haemoglobin & Screen"}
                </button>
              </section>

              <section className="card">
                <h2>2. AI Estimate, CAM Saliency &amp; Advice</h2>
                {!latestResult ? (
                  <div className="empty-state">
                    <Eye size={38} />
                    <p>Capture a lower-eyelid conjunctiva photo or choose a held-out clinical test sample to inspect OcuSense results.</p>
                  </div>
                ) : (
                  <div className="result-stack">
                    <div className="hb-banner">
                      <div>
                        <span className="hb-label">Estimated Haemoglobin</span>
                        <div className="hb-value">{latestResult.hb_estimate?.toFixed(1) ?? "--"} <span>g/dL</span></div>
                        {latestResult.hb_interval && (
                          <div className="hb-ci">
                            90% Conformal Interval: {latestResult.hb_interval.low} – {latestResult.hb_interval.high} g/dL
                          </div>
                        )}
                      </div>
                      <div className="sev-block">
                        <span className={`sev-badge sev-${latestResult.severity?.level || "unknown"}`}>
                          {(latestResult.severity?.level || "unknown").toUpperCase()}
                        </span>
                        <small>Anemia Prob: {Math.round((latestResult.anemia_probability ?? 0) * 100)}%</small>
                        <small>Model: {latestResult.model_version}</small>
                        <small>ROI: {latestResult.roi_source} ({latestResult.latency_ms} ms)</small>
                      </div>
                    </div>

                    {latestResult.severity?.borderline && (
                      <div className="alert-warn">
                        Borderline Case: 90% conformal interval straddles WHO cutoff ({latestResult.severity.threshold_used} g/dL). Refer for confirmatory CBC test.
                      </div>
                    )}

                    <div className="triple-images">
                      <figure>
                        <ProtectedImage url={latestResult.images.original_url} alt="Original" />
                        <figcaption>Captured Input</figcaption>
                      </figure>
                      <figure>
                        <ProtectedImage url={latestResult.images.roi_url} alt="Segmented ROI" />
                        <figcaption>Conjunctiva ROI</figcaption>
                      </figure>
                      <figure>
                        <ProtectedImage url={latestResult.images.heatmap_url} alt="CAM Saliency" />
                        <figcaption>CNN CAM Saliency</figcaption>
                      </figure>
                    </div>

                    {latestResult.explanation?.top_features?.length > 0 && (
                      <div className="sub-panel">
                        <h4>Top Biomarker Attribution Drivers</h4>
                        {latestResult.explanation.top_features.map((f) => (
                          <div key={f.name} className="driver-row">
                            <span>{f.label} ({f.value})</span>
                            <strong className={f.effect >= 0 ? "pos-eff" : "neg-eff"}>
                              {f.effect >= 0 ? "+" : ""}{f.effect} g/dL
                            </strong>
                          </div>
                        ))}
                      </div>
                    )}

                    {latestResult.advice && (
                      <div className="sub-panel">
                        <h4><CheckCircle2 size={15} /> {latestResult.advice.title}</h4>
                        <p>{latestResult.advice.summary}</p>
                        <ul>
                          {latestResult.advice.foods.slice(0, 3).map((food) => (
                            <li key={food}>{food}</li>
                          ))}
                        </ul>
                        {latestResult.advice.referral && (
                          <p><strong>Referral:</strong> {latestResult.advice.referral}</p>
                        )}
                      </div>
                    )}

                    <div className="modal-actions">
                      <button
                        type="button"
                        className="btn-primary"
                        onClick={() => void handleDownloadPdf(latestResult.report_pdf_url, latestResult.screening_id)}
                      >
                        <FileText size={16} /> Download PDF Report
                      </button>
                    </div>
                  </div>
                )}
              </section>
            </div>
          )}

          {activeTab === "trends" && (
            <div className="card">
              <div className="card-head">
                <h2>Longitudinal Hb Tracking — {selectedPatient?.patient_code || ""}</h2>
                <select className="text-input narrow-select" value={selectedPatientId} onChange={(e) => setSelectedPatientId(e.target.value)}>
                  {patients.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.patient_code} ({p.display_name || p.village})
                    </option>
                  ))}
                </select>
              </div>
              <HbTrendChart points={trends} cutoff={selectedPatient?.sex === "M" && selectedPatient.age_years >= 15 ? 13 : 12} />
              <h3>Screening History ({patientScreenings.length})</h3>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Hb (g/dL)</th>
                      <th>90% Interval</th>
                      <th>Severity</th>
                      <th>ROI Method</th>
                      <th>PDF</th>
                    </tr>
                  </thead>
                  <tbody>
                    {patientScreenings.map((s) => (
                      <tr key={s.screening_id}>
                        <td>{(s.captured_at || "").slice(0, 10)}</td>
                        <td><strong>{s.hb_estimate?.toFixed(1) ?? "Rejected"}</strong></td>
                        <td>{s.hb_interval ? `${s.hb_interval.low}–${s.hb_interval.high}` : "-"}</td>
                        <td><span className={`sev-badge sev-${s.severity?.level || "unknown"}`}>{s.severity?.level || s.status}</span></td>
                        <td>{s.roi_source}</td>
                        <td>
                          <button type="button" className="btn-link" onClick={() => void handleDownloadPdf(s.report_pdf_url, s.screening_id)}>
                            PDF
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {activeTab === "supervisor" && summary && (
            <div className="stack-col">
              <div className="kpi-grid">
                <div className="kpi-card"><span>Total Screenings</span><strong>{summary.total_screenings}</strong></div>
                <div className="kpi-card"><span>Anaemia Rate</span><strong>{Math.round(summary.anemic_rate * 100)}%</strong></div>
                <div className="kpi-card"><span>Severe Referrals</span><strong>{summary.severe_count}</strong></div>
                <div className="kpi-card"><span>Mean Hb</span><strong>{summary.mean_hb ?? "--"} g/dL</strong></div>
                <div className="kpi-card"><span>Quality Rejections</span><strong>{summary.rejected_quality_count}</strong></div>
              </div>

              <div className="grid-two">
                <section className="card">
                  <div className="card-head">
                    <h2>Indore District GIS Prevalence Map</h2>
                    <button type="button" className="btn-secondary btn-sm" onClick={() => void handleDownloadCsv()}>
                      <Download size={14} /> Export CSV
                    </button>
                  </div>
                  <GeoMap facilities={geoPoints} />
                </section>

                <section className="card">
                  <h2>Submit Lab CBC Verification Review</h2>
                  <form onSubmit={handleSubmitReview} className="stack-form">
                    <label>
                      Screening Case
                      <select className="text-input" value={reviewTargetId} onChange={(e) => setReviewTargetId(e.target.value)}>
                        {allScreenings.filter((s) => s.hb_estimate !== null).map((s) => (
                          <option key={s.screening_id} value={s.screening_id}>
                            {s.patient_code} — AI {s.hb_estimate} g/dL ({s.severity?.level})
                          </option>
                        ))}
                      </select>
                    </label>
                    <div className="form-row">
                      <label>
                        Clinician Decision
                        <select className="text-input" value={reviewDecision} onChange={(e) => setReviewDecision(e.target.value as "agree" | "disagree" | "refer")}>
                          <option value="agree">Agree with AI Screen</option>
                          <option value="refer">Confirm &amp; Refer to CHC/DH</option>
                          <option value="disagree">Disagree (Clinical Override)</option>
                        </select>
                      </label>
                      <label>
                        Lab CBC Hb (g/dL)
                        <input className="text-input" type="number" step="0.1" min="2" max="22" value={reviewLabHb} onChange={(e) => setReviewLabHb(e.target.value)} placeholder="e.g. 10.4" />
                      </label>
                    </div>
                    <label>
                      Clinical Remark
                      <input className="text-input" value={reviewRemark} onChange={(e) => setReviewRemark(e.target.value)} placeholder="CBC confirmed / IFA started..." />
                    </label>
                    {reviewMsg && <div className="alert-info">{reviewMsg}</div>}
                    <button type="submit" className="btn-primary">Save Review &amp; Update Agreement</button>
                  </form>

                  {agreement && (
                    <div className="sub-panel">
                      <h4>AI vs Laboratory Agreement (n={agreement.paired_count})</h4>
                      <p>
                        MAE: <strong>{agreement.mae ?? "--"} g/dL</strong> &bull; RMSE: <strong>{agreement.rmse ?? "--"} g/dL</strong> &bull; Mean Bias: <strong>{agreement.mean_bias ?? "--"} g/dL</strong>
                      </p>
                    </div>
                  )}
                </section>
              </div>
            </div>
          )}

          {activeTab === "models" && activeModel && (
            <div className="card">
              <div className="card-head">
                <h2>Active Model Card — {activeModel.version}</h2>
                <button type="button" className="btn-secondary btn-sm" onClick={() => user && void loadWorkspaceData(user)}>
                  <RefreshCw size={14} /> Refresh
                </button>
              </div>
              <pre className="json-box">{JSON.stringify(activeModel.metrics, null, 2)}</pre>
            </div>
          )}
        </main>
      )}

      {showCamera && (
        <CameraCaptureModal
          onCaptureDataUrl={(url) => {
            setCapturedDataUrl(url);
            setManualBbox(null);
          }}
          onClose={() => setShowCamera(false)}
        />
      )}
    </div>
  );
}

export default App;
