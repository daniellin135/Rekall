import { db } from "@/lib/db";
import { getSessionUserId } from "@/lib/session";
import { redirect } from "next/navigation";
import { logoutAction } from "@/app/auth/actions";
import {
  deleteContextDbAction,
  removeGmailAction,
  deleteFaceEmbeddingsAction,
} from "./actions";

export default function AccountPage() {
  const userId = getSessionUserId();
  if (!userId) redirect("/auth");

  const row = db.prepare(`
    SELECT u.full_name, u.email,
           d.device_id, d.gmail, d.voice_sample_name, d.terms_accepted,
           d.context_db_deleted, d.face_embeddings_count
    FROM users u
    JOIN user_data d ON d.user_id = u.id
    WHERE u.id = ?
  `).get(userId) as any;

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 via-purple-50 to-pink-50 p-8">
      <div className="max-w-4xl mx-auto">
        <div className="bg-white rounded-2xl shadow-2xl overflow-hidden">
          <div className="p-8 border-b border-gray-100 flex items-start justify-between">
            <div>
              <h1 className="text-3xl font-bold text-gray-900">Account</h1>
              <p className="text-gray-600 mt-2">
                Manage your stored data and linked accounts anytime.
              </p>
              <div className="text-sm text-gray-600 mt-3">
                <span className="font-semibold">{row.full_name}</span> •{" "}
                <span className="font-mono">{row.email}</span>
              </div>
              <div className="text-xs text-gray-500 mt-2">
                Terms accepted: {row.terms_accepted ? "Yes" : "No"}
              </div>
            </div>

            <form action={logoutAction}>
              <button className="rounded-xl px-4 py-2 border-2 border-gray-300 bg-white text-gray-700 font-semibold hover:bg-gray-50 transition">
                Log out
              </button>
            </form>
          </div>

          <div className="p-8 space-y-6">
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              <InfoCard label="Device" value={row.device_id || "—"} mono />
              <InfoCard label="Linked Gmail" value={row.gmail || "—"} mono />
              <InfoCard label="Voice sample" value={row.voice_sample_name || "—"} mono />
            </div>

            <ActionCard
              title="Remove context database"
              desc="Deletes stored conversation context used for assistance."
              status={`Status: ${row.context_db_deleted ? "Deleted" : "Stored"}`}
              disabled={!!row.context_db_deleted}
              action={deleteContextDbAction}
              buttonText="Delete"
              danger
            />

            <ActionCard
              title="Unlink Gmail"
              desc="Removes Gmail from your profile and disables calendar writes until re-linked."
              status=""
              disabled={!row.gmail}
              action={removeGmailAction}
              buttonText="Unlink"
            />

            <ActionCard
              title="Delete face embeddings"
              desc="Removes stored face embeddings/templates for recognition."
              status={`Stored embeddings: ${row.face_embeddings_count}`}
              disabled={row.face_embeddings_count === 0}
              action={deleteFaceEmbeddingsAction}
              buttonText="Delete"
              danger
            />
          </div>
        </div>
      </div>
    </div>
  );
}

function InfoCard({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="bg-white rounded-2xl p-5 border border-gray-200 shadow-sm">
      <div className="text-sm font-semibold text-gray-900">{label}</div>
      <div className={(mono ? "font-mono " : "") + "text-gray-700 mt-2"}>{value}</div>
    </div>
  );
}

function ActionCard({
  title,
  desc,
  status,
  disabled,
  action,
  buttonText,
  danger,
}: {
  title: string;
  desc: string;
  status: string;
  disabled?: boolean;
  action: any;
  buttonText: string;
  danger?: boolean;
}) {
  return (
    <div className="rounded-2xl border border-gray-200 p-6">
      <div className="flex items-start justify-between gap-6">
        <div>
          <div className="font-semibold text-gray-900">{title}</div>
          <div className="text-sm text-gray-600 mt-1">{desc}</div>
          {status ? (
            <div className="text-sm mt-3">
              <span className="inline-flex items-center rounded-full px-3 py-1 ring-1 bg-gray-50 text-gray-700 ring-gray-200">
                {status}
              </span>
            </div>
          ) : null}
        </div>
        <form action={action}>
          <button
            disabled={disabled}
            className={[
              "px-4 py-2 rounded-xl font-semibold transition disabled:opacity-50 disabled:cursor-not-allowed",
              danger
                ? "bg-red-600 text-white hover:bg-red-700"
                : "bg-amber-600 text-white hover:bg-amber-700",
            ].join(" ")}
          >
            {buttonText}
          </button>
        </form>
      </div>
    </div>
  );
}
