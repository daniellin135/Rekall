"use server";

import { redirect } from "next/navigation";
import { db } from "@/lib/db";
import { getSessionUserId } from "@/lib/session";

export async function saveSetupAction(formData: FormData) {
  const userId = getSessionUserId();
  if (!userId) redirect("/auth");

  const deviceId = String(formData.get("deviceId") || "").trim();
  const gmail = String(formData.get("gmail") || "").trim();
  const voiceSampleName = String(formData.get("voiceSampleName") || "").trim();
  const termsAccepted = String(formData.get("termsAccepted") || "") === "true";

  db.prepare(
    `UPDATE user_data
     SET device_id = ?, gmail = ?, voice_sample_name = ?, terms_accepted = ?
     WHERE user_id = ?`
  ).run(
    deviceId || null,
    gmail || null,
    voiceSampleName || null,
    termsAccepted ? 1 : 0,
    userId
  );

  redirect("/account");
}
