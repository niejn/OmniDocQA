import { redirect } from "next/navigation";

// Compatibility entry for old bookmarks. FastAPI serves the built Vue client.
export default function Home() {
  redirect(process.env.BACKEND_API_BASE_URL || "http://127.0.0.1:8000/");
}
