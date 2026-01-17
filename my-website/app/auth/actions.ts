"use server";

import bcrypt from "bcryptjs";
import { redirect } from "next/navigation";
import { db } from "@/lib/db";
import { setSession, clearSession } from "@/lib/session";

function normalizeEmail(email: string) {
  return email.trim().toLowerCase();
}

export async function signupAction(formData: FormData) {
  const fullName = String(formData.get("fullName") || "").trim();
  const email = normalizeEmail(String(formData.get("email") || ""));
  const password = String(formData.get("password") || "");

  if (fullName.length < 2) throw new Error("Name too short");
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email)) throw new Error("Invalid email");
  if (password.length < 8) throw new Error("Password must be 8+ chars");

  const hash = await bcrypt.hash(password, 10);

  const insertUser = db.prepare(
    `INSERT INTO users (full_name, email, password_hash, created_at)
     VALUES (?, ?, ?, ?)`
  );
  const insertUserData = db.prepare(
    `INSERT INTO user_data (user_id, face_embeddings_count)
     VALUES (?, ?)`
  );

  const now = new Date().toISOString();

  const tx = db.transaction(() => {
    const info = insertUser.run(fullName, email, hash, now);
    const userId = Number(info.lastInsertRowid);
    insertUserData.run(userId, 3); // demo default
    return userId;
  });

  const userId = tx();
  await setSession(userId);
  redirect("/setup");
}

export async function loginAction(formData: FormData) {
  const email = normalizeEmail(String(formData.get("email") || ""));
  const password = String(formData.get("password") || "");

  const user = db
    .prepare(`SELECT id, password_hash FROM users WHERE email = ?`)
    .get(email) as { id: number; password_hash: string } | undefined;

  if (!user) throw new Error("Invalid credentials");

  const ok = await bcrypt.compare(password, user.password_hash);
  if (!ok) throw new Error("Invalid credentials");

  setSession(user.id);
  redirect("/setup");
}

export async function logoutAction() {
  await clearSession();
  redirect("/auth");
}
