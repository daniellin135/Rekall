"use client";

import React, { useMemo, useState } from "react";
import { useRouter } from "next/navigation";

/* ----------------- helpers ----------------- */

function cx(...classes: Array<string | false | null | undefined>) {
  return classes.filter(Boolean).join(" ");
}

/* ----------------- types ----------------- */

type Account = {
  id: string;
  fullName: string;
  gmail: string;
  createdAt: string;
};

/* ----------------- component ----------------- */

export default function SetupClient() {
  const router = useRouter();

  const [step, setStep] = useState<"choice" | "signup" | "login">("choice");

  // signup
  const [fullName, setFullName] = useState("");
  const [gmail, setGmail] = useState("");
  const [accepted, setAccepted] = useState(false);

  // login
  const [loginEmail, setLoginEmail] = useState("");

  const isGmailValid = (email: string) =>
    /^[^\s@]+@gmail\.com$/i.test(email);

  const canSignup =
    fullName.trim().length >= 2 &&
    isGmailValid(gmail) &&
    accepted;

  /* ----------------- handlers ----------------- */

  function handleCreateAccount() {
    if (!canSignup) return;

    const account: Account = {
      id: crypto.randomUUID(),
      fullName: fullName.trim(),
      gmail: gmail.trim(),
      createdAt: new Date().toISOString(),
    };

    // demo persistence
    localStorage.setItem("rekall_account", JSON.stringify(account));

    // after setup → account page
    router.push("/account");
  }

  function handleLogin() {
    if (!isGmailValid(loginEmail)) return;

    const stored = localStorage.getItem("rekall_account");
    if (!stored) {
      alert("No account found. Please set up first.");
      return;
    }

    const acc: Account = JSON.parse(stored);
    if (acc.gmail !== loginEmail.trim()) {
      alert("Email does not match existing account.");
      return;
    }

    router.push("/account");
  }

  /* ----------------- UI ----------------- */

  return (
    <div className="min-h-screen flex items-center justify-center bg-gradient-to-br from-blue-50 to-purple-50 p-6">
      <div className="w-full max-w-md bg-white rounded-2xl shadow-xl p-8 space-y-6">

        {/* ---------- STEP: CHOICE ---------- */}
        {step === "choice" && (
          <>
            <h1 className="text-3xl font-bold text-center">
              Rekall
            </h1>
            <p className="text-center text-gray-600">
              Set up a new device or sign in
            </p>

            <button
              onClick={() => setStep("signup")}
              className="w-full py-3 rounded-xl bg-blue-600 text-white font-semibold hover:bg-blue-700 transition"
            >
              Set up new account
            </button>

            <button
              onClick={() => setStep("login")}
              className="w-full py-3 rounded-xl border border-gray-300 font-semibold hover:bg-gray-50 transition"
            >
              Log in
            </button>
          </>
        )}

        {/* ---------- STEP: SIGNUP ---------- */}
        {step === "signup" && (
          <>
            <h2 className="text-2xl font-bold">Create account</h2>

            <input
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
              placeholder="Full name"
              className="w-full px-4 py-3 border rounded-xl"
            />

            <input
              value={gmail}
              onChange={(e) => setGmail(e.target.value)}
              placeholder="your.email@gmail.com"
              className="w-full px-4 py-3 border rounded-xl"
            />

            <label className="flex items-start gap-3 text-sm">
              <input
                type="checkbox"
                checked={accepted}
                onChange={(e) => setAccepted(e.target.checked)}
                className="mt-1"
              />
              <span>
                I agree to the Terms & Privacy Policy
              </span>
            </label>

            <button
              onClick={handleCreateAccount}
              disabled={!canSignup}
              className={cx(
                "w-full py-3 rounded-xl font-semibold transition",
                canSignup
                  ? "bg-blue-600 text-white hover:bg-blue-700"
                  : "bg-gray-200 text-gray-400 cursor-not-allowed"
              )}
            >
              Create account
            </button>

            <button
              onClick={() => setStep("choice")}
              className="w-full text-sm text-gray-500 hover:underline"
            >
              ← Back
            </button>
          </>
        )}

        {/* ---------- STEP: LOGIN ---------- */}
        {step === "login" && (
          <>
            <h2 className="text-2xl font-bold">Log in</h2>

            <input
              value={loginEmail}
              onChange={(e) => setLoginEmail(e.target.value)}
              placeholder="your.email@gmail.com"
              className="w-full px-4 py-3 border rounded-xl"
            />

            <button
              onClick={handleLogin}
              disabled={!isGmailValid(loginEmail)}
              className={cx(
                "w-full py-3 rounded-xl font-semibold transition",
                isGmailValid(loginEmail)
                  ? "bg-blue-600 text-white hover:bg-blue-700"
                  : "bg-gray-200 text-gray-400 cursor-not-allowed"
              )}
            >
              Log in
            </button>

            <button
              onClick={() => setStep("choice")}
              className="w-full text-sm text-gray-500 hover:underline"
            >
              ← Back
            </button>
          </>
        )}

      </div>
    </div>
  );
}
