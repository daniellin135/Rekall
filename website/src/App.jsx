import React, { useEffect, useMemo, useState } from "react";

function cx(...classes) {
  return classes.filter(Boolean).join(" ");
}

function GmailHint({ value }) {
  const ok = useMemo(() => {
    const v = (value || "").trim();
    if (!v) return false;
    return /^[^\s@]+@gmail\.com$/i.test(v);
  }, [value]);

  return (
    <div className="text-sm mt-2">
      <span
        className={cx(
          "inline-flex items-center rounded-full px-3 py-1.5 text-xs font-medium transition-all duration-300",
          ok ? "bg-emerald-100 text-emerald-700 shadow-sm" : "bg-amber-100 text-amber-700"
        )}
      >
        {ok ? "✓ Valid Gmail address" : "Please enter a Gmail address"}
      </span>
    </div>
  );
}

function ProgressDots({ step, total }) {
  return (
    <div className="flex items-center gap-2">
      {Array.from({ length: total }).map((_, i) => {
        const active = i === step;
        const done = i < step;
        return (
          <div
            key={i}
            className={cx(
              "h-2 rounded-full transition-all duration-500",
              active
                ? "w-8 bg-gradient-to-r from-blue-500 to-purple-500"
                : done
                ? "w-2 bg-blue-400"
                : "w-2 bg-gray-300"
            )}
          />
        );
      })}
    </div>
  );
}

function Card({ title, subtitle, children, right }) {
  return (
    <div className="w-full h-full bg-white overflow-hidden flex flex-col">
      <div className="flex items-start justify-between gap-6 border-b border-gray-200 p-8 bg-white shrink-0">
        <div className="flex-1">
          <h1 className="text-3xl font-bold tracking-tight text-gray-900">
            {title}
          </h1>
          {subtitle ? <p className="mt-3 text-base text-gray-600 leading-relaxed">{subtitle}</p> : null}
        </div>
        {right ? <div className="shrink-0 mt-1">{right}</div> : null}
      </div>
      <div className="flex-1 overflow-y-auto p-8">{children}</div>
    </div>
  );
}

function PrimaryButton({ children, onClick, disabled, type = "button" }) {
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={cx(
        "inline-flex items-center justify-center rounded-xl px-8 py-3.5 text-sm font-semibold",
        "transition-all duration-300",
        disabled
          ? "cursor-not-allowed bg-gray-200 text-gray-400"
          : "bg-gray-900 text-white hover:bg-gray-800 hover:shadow-lg hover:scale-[1.02] active:scale-[0.98]"
      )}
    >
      {children}
    </button>
  );
}

function SecondaryButton({ children, onClick, disabled }) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className={cx(
        "inline-flex items-center justify-center rounded-xl px-8 py-3.5 text-sm font-semibold",
        "transition-all duration-300",
        disabled
          ? "cursor-not-allowed border border-gray-200 bg-white text-gray-400"
          : "border-2 border-gray-900 bg-white text-gray-900 hover:bg-gray-900 hover:text-white active:scale-[0.98]"
      )}
    >
      {children}
    </button>
  );
}

function InlineNotice({ kind = "info", title, children }) {
  const styles =
    kind === "success"
      ? "border-emerald-200 bg-emerald-50 text-emerald-900"
      : kind === "warning"
      ? "border-amber-200 bg-amber-50 text-amber-900"
      : "border-gray-200 bg-gray-50 text-gray-700";

  const icon = kind === "success" ? "✓" : kind === "warning" ? "⚠" : "ℹ";

  return (
    <div className={cx("rounded-xl border p-4", styles)}>
      <div className="flex items-start gap-3">
        <span className="text-base">{icon}</span>
        <div className="flex-1">
          {title ? <div className="text-sm font-semibold mb-1">{title}</div> : null}
          <div className="text-sm leading-relaxed">{children}</div>
        </div>
      </div>
    </div>
  );
}

function GlassesImage({ connected = false, scanning = false }) {
  return (
    <div className="relative flex items-center justify-center p-8">
      <div className={cx(
        "relative transition-all duration-500",
        scanning && "animate-pulse"
      )}>
        {/* Glasses SVG Icon */}
        <svg width="200" height="100" viewBox="0 0 420 170" fill="none" xmlns="http://www.w3.org/2000/svg">
          <rect x="14" y="14" width="392" height="142" rx="30" fill="#374151" stroke="white" strokeWidth="8"/>
          <rect x="45" y="45" width="130" height="80" rx="15" fill="#1F2937"/>
          <rect x="245" y="45" width="130" height="80" rx="15" fill="#1F2937"/>
          <circle cx="210" cy="30" r="15" fill="#374151" stroke="white" strokeWidth="6"/>
          <path d="M140 85 L180 85" stroke="#374151" strokeWidth="20" strokeLinecap="round"/>
          <path d="M240 85 L280 85" stroke="#374151" strokeWidth="20" strokeLinecap="round"/>
        </svg>
        
        {/* Status indicator */}
        <div
          className={cx(
            "absolute -top-2 -right-2 h-6 w-6 rounded-full border-4 border-white transition-all duration-300",
            connected ? "bg-emerald-500 shadow-lg shadow-emerald-500/50" : "bg-gray-400"
          )}
        />
      </div>
    </div>
  );
}

function TermsModal({ open, onClose, onAccept, accepted }) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm p-4 animate-in fade-in duration-200">
      <div className="w-full max-w-2xl rounded-2xl bg-white shadow-2xl animate-in zoom-in-95 duration-200">
        <div className="flex items-start justify-between gap-4 border-b border-gray-200 p-6">
          <div>
            <div className="text-xl font-bold text-gray-900">Terms & Conditions</div>
            <div className="mt-1 text-sm text-gray-600">Please review before continuing</div>
          </div>
          <button
            onClick={onClose}
            className="rounded-lg p-2 text-gray-500 hover:bg-gray-100 hover:text-gray-900 transition-all"
            aria-label="Close"
          >
            <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
            </svg>
          </button>
        </div>

        <div className="max-h-[55vh] overflow-auto p-6 text-sm leading-relaxed text-gray-700">
          <p className="font-semibold text-gray-900 mb-4">
            Rekall glasses may record audio and/or capture camera frames to provide the product experience.
            You are responsible for complying with applicable laws and obtaining consent when required.
          </p>
          <ul className="space-y-3">
            <li className="flex gap-3">
              <span className="font-bold text-gray-900">•</span>
              <div><b className="text-gray-900">Notice & consent:</b> Inform people nearby when recording is active.</div>
            </li>
            <li className="flex gap-3">
              <span className="font-bold text-gray-900">•</span>
              <div><b className="text-gray-900">Data handling:</b> In this demo, your Gmail and voice sample are not uploaded anywhere.</div>
            </li>
            <li className="flex gap-3">
              <span className="font-bold text-gray-900">•</span>
              <div><b className="text-gray-900">Safety:</b> Do not use while driving.</div>
            </li>
            <li className="flex gap-3">
              <span className="font-bold text-gray-900">•</span>
              <div><b className="text-gray-900">Privacy:</b> Avoid recording in sensitive environments.</div>
            </li>
          </ul>
          <p className="mt-4 text-gray-900 font-semibold">
            By accepting, you acknowledge the above and agree to comply with applicable privacy requirements.
          </p>
        </div>

        <div className="flex items-center justify-between gap-3 border-t border-gray-200 p-6 bg-gray-50">
          <div className="text-sm text-gray-600">
            Status: <span className={cx("font-semibold", accepted ? "text-emerald-600" : "text-gray-900")}>{accepted ? "Accepted" : "Pending"}</span>
          </div>
          <div className="flex items-center gap-2">
            <SecondaryButton onClick={onClose}>Close</SecondaryButton>
            <PrimaryButton
              onClick={() => {
                onAccept?.();
                onClose?.();
              }}
            >
              Accept Terms
            </PrimaryButton>
          </div>
        </div>
      </div>
    </div>
  );
}

export default function App() {
  const [step, setStep] = useState(0);
  const totalSteps = 4;

  const [scanning, setScanning] = useState(false);
  const [found, setFound] = useState(false);
  const [selectedDevice, setSelectedDevice] = useState(null);

  const [gmail, setGmail] = useState("");
  const [wavFile, setWavFile] = useState(null);
  const [consentChecked, setConsentChecked] = useState(false);
  const [termsOpen, setTermsOpen] = useState(false);
  const [termsAccepted, setTermsAccepted] = useState(false);

  const [setupLoading, setSetupLoading] = useState(false);

  const isGmailValid = useMemo(() => /^[^\s@]+@gmail\.com$/i.test((gmail || "").trim()), [gmail]);
  const isWavValid = useMemo(() => {
    if (!wavFile) return false;
    const nameOk = wavFile.name.toLowerCase().endsWith(".wav");
    const typeOk = !wavFile.type || wavFile.type === "audio/wav" || wavFile.type === "audio/wave" || wavFile.type === "audio/x-wav";
    return nameOk || typeOk;
  }, [wavFile]);

  useEffect(() => {
    if (step !== 1) return;
    if (!scanning) return;

    setFound(false);
    setSelectedDevice(null);

    // Simulate realistic scanning - find device after random time between 2-4 seconds
    const scanDuration = 2000 + Math.random() * 2000;
    
    const timeout = setTimeout(() => {
      setFound(true);
      setScanning(false);
    }, scanDuration);

    return () => clearTimeout(timeout);
  }, [step, scanning]);

  async function runSetup() {
    setSetupLoading(true);
    await new Promise((r) => setTimeout(r, 1200));
    setSetupLoading(false);
    setStep(3);
  }

  const headerRight = <ProgressDots step={step} total={totalSteps} />;

  return (
    <div className="w-screen h-screen bg-gradient-to-br from-gray-50 to-gray-100 text-gray-900">
      <div className="w-full h-full flex flex-col">
        {/* Header */}
        <div className="flex items-center justify-between px-8 py-6 border-b border-gray-200 bg-white shadow-sm shrink-0">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-gray-900 rounded-lg flex items-center justify-center">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                <rect x="2" y="8" width="20" height="8" rx="2" fill="white"/>
                <rect x="4" y="10" width="6" height="4" rx="1" fill="#1F2937"/>
                <rect x="14" y="10" width="6" height="4" rx="1" fill="#1F2937"/>
                <circle cx="12" cy="8" r="1.5" fill="white"/>
              </svg>
            </div>
            <div>
              <div className="text-sm font-bold text-gray-900 tracking-tight">rekall</div>
              <div className="text-xs text-gray-600">Glasses Setup</div>
            </div>
          </div>
        </div>

        {/* Content */}
        <div className="flex-1 overflow-hidden">
          {step === 0 ? (
            <Card
              title="Set up your Rekall glasses"
              subtitle="This guided flow connects your glasses and personalizes your experience."
              right={headerRight}
            >
              <div className="max-w-5xl mx-auto">
                <div className="grid gap-12 lg:grid-cols-[1fr_auto] lg:items-center">
                  <div className="space-y-8">
                    <div className="space-y-4">
                      <div className="flex items-start gap-4">
                        <div className="flex-shrink-0 w-8 h-8 rounded-full bg-gray-900 text-white text-sm font-bold flex items-center justify-center">1</div>
                        <div>
                          <div className="font-semibold text-gray-900">Select your glasses</div>
                          <div className="text-sm text-gray-600 mt-1">Scan and connect to your device</div>
                        </div>
                      </div>
                      <div className="flex items-start gap-4">
                        <div className="flex-shrink-0 w-8 h-8 rounded-full bg-gray-900 text-white text-sm font-bold flex items-center justify-center">2</div>
                        <div>
                          <div className="font-semibold text-gray-900">Add your information</div>
                          <div className="text-sm text-gray-600 mt-1">Google Calendar and voice sample</div>
                        </div>
                      </div>
                      <div className="flex items-start gap-4">
                        <div className="flex-shrink-0 w-8 h-8 rounded-full bg-gray-900 text-white text-sm font-bold flex items-center justify-center">3</div>
                        <div>
                          <div className="font-semibold text-gray-900">Accept terms</div>
                          <div className="text-sm text-gray-600 mt-1">Review and accept privacy policy</div>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-4">
                      <PrimaryButton onClick={() => setStep(1)}>Begin Setup</PrimaryButton>
                    </div>
                  </div>

                  <div className="flex justify-center lg:justify-end">
                    <GlassesImage connected={false} />
                  </div>
                </div>
              </div>
            </Card>
          ) : null}

          {step === 1 ? (
            <Card
              title="Select your glasses"
              subtitle="Scanning for nearby Rekall glasses in pairing mode."
              right={headerRight}
            >
              <div className="max-w-5xl mx-auto">
                <div className="grid gap-12 lg:grid-cols-[1fr_auto] lg:items-start">
                  <div className="space-y-8">
                    <div className="rounded-2xl border border-gray-800/10 bg-gradient-to-br from-gray-900 to-gray-800 p-8 shadow-2xl">
                      <div className="flex items-center justify-between gap-4 mb-6">
                        <div>
                          <div className="text-base font-bold text-white">Device Discovery</div>
                          <div className="mt-1 text-sm text-gray-400">
                            {scanning ? "Scanning nearby devices..." : found ? "Device found" : "Ready to scan"}
                          </div>
                        </div>
                        <SecondaryButton
                          onClick={() => {
                            setScanning(false);
                            setFound(false);
                            setSelectedDevice(null);
                            setTimeout(() => setScanning(true), 0);
                          }}
                          disabled={scanning}
                        >
                          {scanning ? (
                            <span className="flex items-center gap-2">
                              <svg className="animate-spin h-4 w-4" fill="none" viewBox="0 0 24 24">
                                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="3"></circle>
                                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                              </svg>
                              Scanning
                            </span>
                          ) : "Scan"}
                        </SecondaryButton>
                      </div>

                      <div className="space-y-4">
                        {!found && scanning ? (
                          <div className="rounded-xl border border-cyan-500/30 bg-cyan-500/10 p-6 backdrop-blur-sm">
                            <div className="flex items-center gap-3">
                              <div className="relative flex h-3 w-3">
                                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-cyan-400 opacity-75"></span>
                                <span className="relative inline-flex rounded-full h-3 w-3 bg-cyan-500"></span>
                              </div>
                              <span className="text-sm font-medium text-cyan-100">Searching for Bluetooth devices...</span>
                            </div>
                          </div>
                        ) : null}

                        {found ? (
                          <button
                            className={cx(
                              "flex w-full items-center justify-between rounded-xl border-2 p-6 text-left transition-all duration-300 group",
                              selectedDevice
                                ? "border-emerald-500/50 bg-emerald-500/10 shadow-lg shadow-emerald-500/20"
                                : "border-gray-700 bg-gray-800/50 hover:bg-gray-700/50 hover:border-gray-600 backdrop-blur-sm"
                            )}
                            onClick={() => {
                              setSelectedDevice({ name: "Rekall Glasses", id: "REKALL-001", signal: "Strong" });
                              setTimeout(() => setStep(2), 450);
                            }}
                          >
                            <div className="flex items-center gap-4">
                              <div className="w-12 h-12 rounded-lg bg-gradient-to-br from-gray-700 to-gray-800 flex items-center justify-center border border-gray-600">
                                <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
                                  <rect x="2" y="8" width="20" height="8" rx="2" fill="white"/>
                                  <rect x="4" y="10" width="6" height="4" rx="1" fill="#1F2937"/>
                                  <rect x="14" y="10" width="6" height="4" rx="1" fill="#1F2937"/>
                                  <circle cx="12" cy="8" r="1.5" fill="white"/>
                                </svg>
                              </div>
                              <div>
                                <div className="text-base font-bold text-white">Rekall Glasses</div>
                                <div className="mt-1 text-sm text-gray-400 flex items-center gap-3">
                                  <span className="font-mono text-xs">REKALL-001</span>
                                  <span>•</span>
                                  <span className="flex items-center gap-1.5">
                                    <div className="w-2 h-2 bg-emerald-500 rounded-full"></div>
                                    Strong signal
                                  </span>
                                </div>
                              </div>
                            </div>
                            <div className="text-white font-semibold flex items-center gap-2 group-hover:translate-x-1 transition-transform">
                              Connect
                              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 5l7 7-7 7" />
                              </svg>
                            </div>
                          </button>
                        ) : null}
                      </div>
                    </div>

                    <div className="flex items-center gap-4">
                      <SecondaryButton onClick={() => setStep(0)}>Back</SecondaryButton>
                    </div>
                  </div>

                  <div className="flex justify-center lg:justify-end">
                    <GlassesImage connected={true} scanning={scanning} />
                  </div>
                </div>
              </div>
            </Card>
          ) : null}

          {step === 2 ? (
            <Card
              title="Personalize Rekall"
              subtitle="Connect your Google Calendar and upload a short voice sample."
              right={headerRight}
            >
              <div className="max-w-4xl mx-auto space-y-8">
                <div className="grid gap-6 md:grid-cols-2">
                  <div className="rounded-2xl border-2 border-gray-200 bg-white p-6 shadow-sm">
                    <label className="text-sm font-bold text-gray-900">Gmail Address</label>
                    <input
                      value={gmail}
                      onChange={(e) => setGmail(e.target.value)}
                      placeholder="yourname@gmail.com"
                      className="mt-3 w-full rounded-xl border-2 border-gray-300 px-4 py-3 text-sm outline-none focus:border-gray-900 focus:ring-4 focus:ring-gray-100 transition-all"
                      inputMode="email"
                      autoComplete="email"
                    />
                    <GmailHint value={gmail} />
                  </div>

                  <div className="rounded-2xl border-2 border-gray-200 bg-white p-6 shadow-sm">
                    <label className="text-sm font-bold text-gray-900">Voice Sample (.wav)</label>
                    <input
                      type="file"
                      accept="audio/wav,.wav"
                      onChange={(e) => {
                        const f = e.target.files?.[0] || null;
                        setWavFile(f);
                      }}
                      className="mt-3 w-full text-sm file:mr-4 file:py-2.5 file:px-4 file:rounded-lg file:border-2 file:border-gray-900 file:text-sm file:font-semibold file:bg-white file:text-gray-900 hover:file:bg-gray-900 hover:file:text-white file:transition-all file:cursor-pointer cursor-pointer"
                    />
                    <div className="mt-3 text-sm">
                      {wavFile ? (
                        <div className="rounded-lg bg-emerald-50 border-2 border-emerald-200 p-3">
                          <div className="font-semibold text-emerald-900">{wavFile.name}</div>
                          <div className="text-xs text-emerald-700 mt-1">
                            {(wavFile.size / 1024).toFixed(1)} KB
                            {isWavValid && " • Valid"}
                          </div>
                        </div>
                      ) : (
                        <div className="text-gray-600">Upload a short clip</div>
                      )}
                    </div>
                  </div>
                </div>

                <div className="rounded-2xl border-2 border-gray-200 bg-white p-6 shadow-sm">
                  <div className="flex items-start gap-4">
                    <input
                      id="consent"
                      type="checkbox"
                      checked={consentChecked}
                      onChange={(e) => setConsentChecked(e.target.checked)}
                      className="mt-1 h-5 w-5 rounded border-gray-300 text-gray-900 focus:ring-gray-900 cursor-pointer"
                    />
                    <div className="flex-1">
                      <label htmlFor="consent" className="text-sm font-bold text-gray-900 cursor-pointer">
                        I understand recording disclosure requirements
                        {!termsAccepted && <span className="text-red-500 ml-1">*</span>}
                      </label>
                      <div className="mt-2 text-sm text-gray-600">
                        <button
                          type="button"
                          className="font-semibold text-gray-900 hover:underline"
                          onClick={() => setTermsOpen(true)}
                        >
                          View full terms →
                        </button>
                      </div>
                    </div>
                  </div>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-4 pt-4">
                  <div className="text-sm text-gray-600 flex items-center gap-2">
                    <div className="w-2 h-2 bg-emerald-500 rounded-full"></div>
                    <span><span className="font-semibold text-gray-900">Rekall Glasses</span> connected</span>
                  </div>

                  <div className="flex items-center gap-4">
                    <SecondaryButton onClick={() => setStep(1)} disabled={setupLoading}>
                      Back
                    </SecondaryButton>
                    <PrimaryButton
                      disabled={
                        setupLoading ||
                        !isGmailValid ||
                        !isWavValid ||
                        !consentChecked ||
                        !termsAccepted
                      }
                      onClick={runSetup}
                    >
                      {setupLoading ? (
                        <span className="flex items-center gap-2">
                          <svg className="animate-spin h-4 w-4" fill="none" viewBox="0 0 24 24">
                            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                            <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                          </svg>
                          Setting up…
                        </span>
                      ) : "Complete Setup"}
                    </PrimaryButton>
                  </div>
                </div>

                <TermsModal
                  open={termsOpen}
                  accepted={termsAccepted}
                  onClose={() => setTermsOpen(false)}
                  onAccept={() => setTermsAccepted(true)}
                />
              </div>
            </Card>
          ) : null}

          {step === 3 ? (
            <Card
              title="Setup Complete"
              subtitle="Your Rekall glasses are ready to use."
              right={headerRight}
            >
              <div className="max-w-5xl mx-auto">
                <div className="grid gap-12 lg:grid-cols-[1fr_auto] lg:items-center">
                  <div className="space-y-8">
                    <div className="rounded-2xl border-2 border-emerald-200 bg-emerald-50 p-6">
                      <div className="flex items-start gap-3">
                        <svg className="w-6 h-6 text-emerald-600 flex-shrink-0" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 12l2 2 4-4m6 2a9 9 0 11-18 0 9 9 0 0118 0z" />
                        </svg>
                        <div>
                          <div className="font-bold text-emerald-900">Setup Complete</div>
                          <div className="text-sm text-emerald-800 mt-1">Your glasses are ready to use</div>
                        </div>
                      </div>
                    </div>

                    <div className="rounded-2xl border-2 border-gray-200 bg-white p-8 shadow-sm">
                      <div className="font-bold text-gray-900 mb-6 text-lg">Configuration</div>
                      <div className="space-y-4">
                        <div className="flex items-start gap-4 p-4 rounded-xl bg-gray-50">
                          <span className="text-gray-600 font-semibold min-w-[120px]">Calendar</span>
                          <span className="text-gray-900 font-medium">{gmail || "(not provided)"}</span>
                        </div>
                        <div className="flex items-start gap-4 p-4 rounded-xl bg-gray-50">
                          <span className="text-gray-600 font-semibold min-w-[120px]">Voice Sample</span>
                          <span className="text-gray-900 font-medium">{wavFile ? wavFile.name : "(not provided)"}</span>
                        </div>
                        <div className="flex items-start gap-4 p-4 rounded-xl bg-gray-50">
                          <span className="text-gray-600 font-semibold min-w-[120px]">Device</span>
                          <span className="text-gray-900 font-medium">Rekall Glasses (REKALL-001)</span>
                        </div>
                      </div>
                    </div>

                    <div className="flex items-center gap-4">
                      <PrimaryButton onClick={() => setStep(0)}>Setup Another Device</PrimaryButton>
                    </div>
                  </div>

                  <div className="flex justify-center lg:justify-end">
                    <div className="relative">
                      <GlassesImage connected={true} />
                      <div className="absolute inset-0 bg-gradient-to-br from-emerald-500/20 to-blue-500/20 rounded-full blur-3xl -z-10"></div>
                    </div>
                  </div>
                </div>
              </div>
            </Card>
          ) : null}
        </div>
      </div>
    </div>
  );
}