"use server";

import { db } from "@/lib/db";
import { getSessionUserId } from "@/lib/session";
import { redirect } from "next/navigation";

function requireUser() {
  const userId = getSessionUserId();
  if (!userId) redirect("/auth");
  return userId;
}

export async function deleteContextDbAction() {
  const userId = requireUser();
  db.prepare(`UPDATE user_data SET context_db_deleted = 1 WHERE user_id = ?`).run(userId);
}

export async function removeGmailAction() {
  const userId = requireUser();
  db.prepare(`UPDATE user_data SET gmail = NULL WHERE user_id = ?`).run(userId);
}

export async function deleteFaceEmbeddingsAction() {
  const userId = requireUser();
  db.prepare(`UPDATE user_data SET face_embeddings_count = 0 WHERE user_id = ?`).run(userId);
}
