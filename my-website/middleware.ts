import { NextResponse } from "next/server";
import type { NextRequest } from "next/server";

export function middleware(req: NextRequest) {
  const url = req.nextUrl;
  const session = req.cookies.get("rekall_session")?.value;

  const isAuthed = !!session;
  const isAuthPage = url.pathname.startsWith("/auth");

  // Require login for setup and account
  if (!isAuthed && (url.pathname.startsWith("/setup") || url.pathname.startsWith("/account"))) {
    url.pathname = "/auth";
    return NextResponse.redirect(url);
  }

  // If logged in, don't allow visiting /auth
  if (isAuthed && isAuthPage) {
    url.pathname = "/setup";
    return NextResponse.redirect(url);
  }

  return NextResponse.next();
}

export const config = {
  matcher: ["/setup/:path*", "/account/:path*", "/auth"],
};
