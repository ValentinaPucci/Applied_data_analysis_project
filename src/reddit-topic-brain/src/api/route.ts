import { NextResponse } from "next/server";

export async function GET() {
  // Temporary data — we’ll plug in your real topics later.
  const topics = [
    { id: "Politics",   color: "#9b5de5", questions: ["—","—","—"] },
    { id: "Music",      color: "#00bbf9", questions: ["—","—","—"] },
    { id: "Technology", color: "#f15bb5", questions: ["—","—","—"] },
  ];
  return NextResponse.json(topics);
}
