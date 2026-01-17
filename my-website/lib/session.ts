// lib/session.ts
import { cookies } from "next/headers";

export const COOKIE_NAME = "rekall_session";

export async function setSession(userId: number) {
  const store = await cookies();
  store.set(COOKIE_NAME, String(userId), {
    httpOnly: true,
    sameSite: "lax",
    secure: process.env.NODE_ENV === "production",
    path: "/",
    // optional:
    // maxAge: 60 * 60 * 24 * 7, // 7 days
  });
}

export async function clearSession() {
  const store = await cookies();
  store.delete(COOKIE_NAME);
}

export async function getSessionUserId(): Promise<number | null> {
  const store = await cookies();
  const val = store.get(COOKIE_NAME)?.value;
  if (!val) return null;
  const n = Number(val);
  return Number.isFinite(n) ? n : null;
}
