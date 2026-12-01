"use client";

import React, { useMemo, useState, useEffect, useCallback, useRef } from "react";
import dynamic from "next/dynamic";

// Client-only load
const Brain3D = dynamic(() => import("@/app/Brain3D"), {
  ssr: false,
  loading: () => (
    <div className="flex h-[40vh] w-full items-center justify-center text-sm text-gray-500">
      Loading 3D brain…
    </div>
  ),
});

type Topic = {
  id: string;
  color: string;
  questions: string[];
};

type PointRow = { label: string; concept: string };

type LightboxImage = { src: string; alt: string };
type IframeLightbox = { src: string; title: string };

// ✅ GitHub Pages base path (your repo name)
const BASE = "/ada-2025-project-merlot";
const withBase = (p: string) => {
  if (!p) return p;

  // Leave absolute URLs + data URIs untouched
  if (/^(https?:)?\/\//.test(p) || p.startsWith("data:")) return p;

  // Avoid double-prefixing
  if (p === BASE || p.startsWith(`${BASE}/`)) return p;

  // Ensure leading slash and prefix
  return p.startsWith("/") ? `${BASE}${p}` : `${BASE}/${p}`;
};

// Reddit brand color
const REDDIT = "#FF4500";
const ROOT_STYLE = { ["--reddit" as any]: REDDIT } as React.CSSProperties;

const ACCESSIBLE_PALETTE = [
  "#FF4500", // reddit orange
  "#F97316", // orange-500
  "#FB923C", // orange-400
  "#DC2626", // red-600
  "#EA580C", // orange-600
  "#B91C1C", // dark red
  "#7C2D12", // brown-red
  "#9A3412", // burnt orange
  "#78350F", // amber-brown
  "#374151", // neutral fallback
];

const hashColor = (s: string) => {
  let h = 0;
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) >>> 0;
  return ACCESSIBLE_PALETTE[h % ACCESSIBLE_PALETTE.length];
};

const RESEARCH_QUESTIONS = [
  "Do subreddit categories exhibit distinct functional roles (sensory / interneuron / motor) based on in-degree and out-degree?",
  "Can we define a functional network of subreddits beyond explicit structural hyperlinks (via temporal co-activation)?",
  "To what extent does functional connectivity transcend structural wiring, and what characterizes these remotely communicating communities?",
  "Can functional co-activation between two subreddits predict the future formation of a structural link?",
  "How does the network reorganize structurally, functionally, and emotionally after the removal/ban of a central subreddit (neuroplasticity)?",
  "How do positive (excitatory) and negative (inhibitory) sentiments propagate within and across subreddit categories?",
  "Which subreddit categories behave as excitatory (increasing downstream activity) vs inhibitory (dampening activity) nodes?",
];

function StickyQuestionCard({
  kicker = "Guiding question",
  question,
  note,
}: {
  kicker?: string;
  question: string;
  note?: string;
}) {
  return (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 shadow-lg backdrop-blur">
      <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[color:var(--reddit)]">
        {kicker}
      </p>
      <p className="mt-3 text-lg font-semibold leading-snug text-slate-50">
        {question}
      </p>
      {note ? (
        <p className="mt-3 text-sm leading-relaxed text-slate-300">{note}</p>
      ) : null}
    </div>
  );
}

function ZoomableImage({
  src,
  alt,
  className,
  onZoom,
}: {
  src: string;
  alt: string;
  className?: string;
  onZoom: (src: string, alt: string) => void;
}) {
  const resolvedSrc = withBase(src);

  return (
    <div className="relative">
      <img
        src={resolvedSrc}
        alt={alt}
        className={`${className ?? ""} cursor-zoom-in`}
        onClick={() => onZoom(resolvedSrc, alt)}
      />
      <button
        type="button"
        onClick={(e) => {
          e.preventDefault();
          e.stopPropagation();
          onZoom(resolvedSrc, alt);
        }}
        className="absolute right-2 top-2 rounded-full border border-slate-700 bg-slate-950/75 px-3 py-1 text-xs text-slate-100 shadow hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
        aria-label="Zoom image"
        title="Zoom"
      >
        Zoom
      </button>
    </div>
  );
}

function ZoomableIframe({
  src,
  title,
  className,
  onZoom,
}: {
  src: string;
  title: string;
  className?: string;
  onZoom: (src: string, title: string) => void;
}) {
  const resolvedSrc = withBase(src);

  return (
    <div className="relative">
      <iframe
        src={resolvedSrc}
        title={title}
        loading="lazy"
        className={
          className ??
          "h-[70vh] min-h-[520px] w-full rounded-lg border border-slate-800 bg-black"
        }
        allowFullScreen
      />
      <button
        type="button"
        onClick={(e) => {
          e.preventDefault();
          e.stopPropagation();
          onZoom(resolvedSrc, title);
        }}
        className="absolute right-2 top-2 rounded-full border border-slate-700 bg-slate-950/75 px-3 py-1 text-xs text-slate-100 shadow hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
        aria-label="Zoom interactive"
        title="Zoom"
      >
        Zoom
      </button>
    </div>
  );
}

export default function TopicBrain3D() {
  const [topics, setTopics] = useState<Topic[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [hoverLabel, setHoverLabel] = useState<string | null>(null);
  const [hoverConcept, setHoverConcept] = useState<string | null>(null);

  // ✅ Read-more toggle for the Merging / Atlas text
  const [showAtlasMore, setShowAtlasMore] = useState<boolean>(false);

  // ✅ Read-more toggle for the Lesion / Lesson text
  const [showLessonMore, setShowLessonMore] = useState<boolean>(false);

  // ✅ Read-more toggle for the Punchline / Wiring vs Rhythm text
  const [showPunchlineMore, setShowPunchlineMore] = useState<boolean>(false);

  // Image lightbox state
  const [lightbox, setLightbox] = useState<LightboxImage | null>(null);
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState<boolean>(false);
  const panStartRef = useRef<{ x: number; y: number } | null>(null);

  // Iframe lightbox state
  const [iframeBox, setIframeBox] = useState<IframeLightbox | null>(null);

  const openLightbox = useCallback((src: string, alt: string) => {
    setIframeBox(null); // avoid two modals
    setLightbox({ src, alt });
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setIsPanning(false);
    panStartRef.current = null;
  }, []);

  const closeLightbox = useCallback(() => {
    setLightbox(null);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    setIsPanning(false);
    panStartRef.current = null;
  }, []);

  const openIframe = useCallback((src: string, title: string) => {
    setLightbox(null); // avoid two modals
    setIframeBox({ src, title });
  }, []);

  const closeIframe = useCallback(() => {
    setIframeBox(null);
  }, []);

  // Keyboard + scroll lock for image lightbox
  useEffect(() => {
    if (!lightbox) return;

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeLightbox();
      if (e.key === "+" || e.key === "=")
        setZoom((z) => Math.min(5, +(z + 0.25).toFixed(2)));
      if (e.key === "-" || e.key === "_")
        setZoom((z) => Math.max(1, +(z - 0.25).toFixed(2)));
      if (e.key.toLowerCase() === "r") {
        setZoom(1);
        setPan({ x: 0, y: 0 });
      }
    };

    document.addEventListener("keydown", onKeyDown);
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = prevOverflow;
    };
  }, [lightbox, closeLightbox]);

  // Keyboard + scroll lock for iframe lightbox
  useEffect(() => {
    if (!iframeBox) return;

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeIframe();
    };

    document.addEventListener("keydown", onKeyDown);
    const prevOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = prevOverflow;
    };
  }, [iframeBox, closeIframe]);

  // Responsive sizing
  const [vw, setVw] = useState<number>(
    typeof window !== "undefined" ? window.innerWidth : 1200
  );
  const [vh, setVh] = useState<number>(
    typeof window !== "undefined" ? window.innerHeight : 800
  );

  useEffect(() => {
    const onResize = () => {
      setVw(window.innerWidth);
      setVh(window.innerHeight);
    };
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  const brainWidth: string = "100%";
  const brainHeight = Math.max(420, Math.round(vh * 0.62));

  // Build topics list from points.json
  // (kept as-is in your project; Brain3D may load points itself)

  const topicMap = useMemo(
    () => new Map(topics.map((t) => [t.id, t])),
    [topics]
  );
  const active = activeId ? topicMap.get(activeId) ?? null : null;

  // Receive hover/click from Brain3D (kept as-is; wire into Brain3D if you already support it there)
  const onHover = useCallback((label: string, concept?: string) => {
    setHoverLabel(label || null);
    setHoverConcept(concept ?? null);
  }, []);

  const onPick = useCallback((label: string, concept?: string) => {
    setHoverLabel(label || null);
    setHoverConcept(concept ?? null);
    setActiveId(concept ?? null);
  }, []);

  const CARD_QUESTIONS = RESEARCH_QUESTIONS.slice(0, 3);

  // ✅ Base-prefixed backgrounds so they work on GitHub Pages
  const RQ_BACKGROUNDS = useMemo(
    () =>
      ["/images/brain.webp", "/images/brain1.webp", "/images/brain2.avif"].map(
        withBase
      ),
    []
  );

  return (
    <main style={ROOT_STYLE} className="min-h-screen bg-slate-950 text-slate-50">
      <header className="sticky top-0 z-40 border-b border-slate-800 bg-slate-950/80 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-6 py-3">
          <div className="flex items-center gap-2">
            <div
              className="h-6 w-6 rounded-full"
              style={{ backgroundColor: "var(--reddit)" }}
            />
            <span className="text-sm font-semibold tracking-tight">
              Data Story
            </span>
          </div>

          <nav className="flex gap-6 text-xs sm:text-sm text-slate-300">
            <a href="#intro" className="hover:text-[color:var(--reddit)]">
              Intro
            </a>
            <a href="#merging" className="hover:text-[color:var(--reddit)]">
              Merging
            </a>
            <a href="#structural" className="hover:text-[color:var(--reddit)]">
              Structural
            </a>
            <a href="#sentiment" className="hover:text-[color:var(--reddit)]">
              Sentiment
            </a>
            <a href="#lesions" className="hover:text-[color:var(--reddit)]">
              Lesions
            </a>
            <a href="#functional" className="hover:text-[color:var(--reddit)]">
              Functional Mapping
            </a>
            <a href="#data" className="hover:text-[color:var(--reddit)]">
              Data
            </a>
          </nav>
        </div>
      </header>

      <section className="relative overflow-hidden bg-black">
        <div className="absolute inset-0">
          <div className="h-full w-full bg-[radial-gradient(circle_at_0%_0%,rgba(255,69,0,0.55)_0,#020617_45%),radial-gradient(circle_at_100%_100%,rgba(255,69,0,0.22)_0,#020617_45%)]" />
          <div className="absolute inset-0 bg-gradient-to-b from-black/10 via-black/60 to-black" />
        </div>

        <div className="relative mx-auto max-w-6xl px-6 py-20 sm:py-28">
          <div className="grid items-center gap-10 lg:grid-cols-[1fr_340px]">
            <div className="flex flex-col items-start">
              <p className="text-xs font-semibold uppercase tracking-[0.25em] text-[color:var(--reddit)]">
                Does Reddit display brain-like behaviours? Can we “Frankenstein” Reddit?
              </p>

              <h1 className="mt-4 max-w-3xl text-4xl font-semibold leading-tight sm:text-5xl">
                Mapping the Collective{" "}
                <span className="text-[color:var(--reddit)]">Reddit Brain</span>
              </h1>

              <p className="mt-4 max-w-xl text-sm text-slate-300 sm:text-base">
                We treat subreddit interactions as a brain-inspired network: categories
                as brain regions, hyperlinks as structural wiring, and temporal
                co-activation as functional connectivity. Using hundreds of thousands
                of hyperlinks and linguistic features, we explore whether Reddit behaves
                like a nervous system.
              </p>
            </div>

            <div className="hidden lg:block justify-self-end">
              <video
                className="w-full"
                autoPlay
                muted
                loop
                playsInline
                preload="auto"
              >
                <source src={withBase("/gif_brain.mp4")} type="video/mp4" />
              </video>
            </div>
          </div>
        </div>
      </section>

      {/* INTRO */}
      <section
        id="intro"
        className="border-t border-slate-800 bg-slate-950 pb-12 pt-10 sm:pb-16 sm:pt-14"
      >
        <div className="mx-auto max-w-6xl px-6">
          <h2 className="text-3xl font-semibold tracking-tight">Introduction</h2>

          <p className="mt-4 max-w-4xl text-sm leading-relaxed text-slate-300 sm:text-base">
            Imagine zooming out from Reddit until individual posts blur away, leaving only
            communities and the signals they exchange. What remains is no longer a forum,
            but something eerily familiar: a sprawling network of units constantly firing,
            synchronizing, and forming functional assemblies. At that scale, Reddit starts
            to resemble less a website, and more a brain.
          </p>

          <p className="mt-4 max-w-4xl text-sm leading-relaxed text-slate-300 sm:text-base">
            In this story, each subreddit becomes a neuron. A hyperlink from one community
            to another is a spike of activity, an action potential jumping across the
            network. Some connections are anatomical: persistent, structural pathways
            carved by repeated links. Others are functional: communities that “light up”
            together because they talk about similar things, share emotional tones, or
            converge linguistically. These functional couplings are invisible at first
            glance, but they emerge when we listen carefully to the language Reddit uses,
            measured through psychological markers such as LIWC features.
          </p>

          <p className="mt-4 max-w-4xl text-sm leading-relaxed text-slate-300 sm:text-base">
            Neuroscientists face a similar challenge. They rarely observe neurons in
            isolation; instead, they search for structure in chaos. Which neurons belong
            to the same region? Which signals are meaningful? Which patterns are noise?
            To make sense of the brain, they rely on atlases, maps that label regions and
            give context to activity. Without them, the brain is just an overwhelming
            tangle of wires.
          </p>

          <p className="mt-4 max-w-4xl text-sm leading-relaxed text-slate-300 sm:text-base">
            Reddit poses the same problem. While the original network contains a rich
            description of every “firing event”, from sentiment to linguistic fingerprints,
            it lacks an atlas. Subreddits are not born with labels like visual cortex or
            motor area. To build a brain-like map, we need a way to anchor communities
            into regions with shared identity and function.
          </p>

          <p className="mt-4 max-w-4xl text-sm leading-relaxed text-slate-300 sm:text-base">
            This is where a second perspective enters the story. A smaller but carefully
            curated dataset assigns semantic categories to a subset of subreddits, covering
            only a fraction of the network, but enough to act as landmarks. When these
            landmarks are projected onto the larger Reddit connectome, they provide
            orientation. Importantly, the linguistic and structural patterns of this subset
            mirror those of the full network, suggesting that these labeled regions are not
            outliers, but representative samples of the whole system.
          </p>

          <p className="mt-3 max-w-4xl text-sm leading-relaxed text-slate-300 sm:text-base">
            Here, a category means a high-level label (e.g., “Technology”, “Sports &amp; Games”, “News &amp; Politics”) assigned to a subreddit for analysis.
          </p>

          <div className="mt-8 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
            <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[color:var(--reddit)]">
              Our analogy (simple, but useful)
            </p>
            <ul className="mt-3 space-y-2 text-sm text-slate-300">
              <li>
                <span className="font-semibold text-slate-200">1 neuron</span> ={" "}
                <span className="font-semibold text-slate-200">1 subreddit</span>
              </li>
              <li>
                <span className="font-semibold text-slate-200">
                  Structural connection
                </span>{" "}
                = hyperlink
              </li>
              <li>
                <span className="font-semibold text-slate-200">
                  Functional connection
                </span>{" "}
                = correlated LIWC feature activity
              </li>
              <li>
                <span className="font-semibold text-slate-200">
                  1 subreddit hyperlink
                </span>{" "}
                = 1 action potential firing between neurons
              </li>
            </ul>
          </div>

          <div className="mt-8">
            <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[color:var(--reddit)]">
              Crash course: neuroscience tools we “steal” (click to jump)
            </p>

            <div className="mt-4 grid gap-4 md:grid-cols-3">
              <a
                href="#merging"
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 transition hover:border-slate-600"
              >
                <p className="text-sm font-semibold text-slate-100">
                  Atlas building
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Do our labeled neurons represent the whole brain?
                </p>
              </a>

              <a
                href="#structural"
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 transition hover:border-slate-600"
              >
                <p className="text-sm font-semibold text-slate-100">
                  Neuron types
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Sensory / interneuron / motor roles from wiring patterns.
                </p>
              </a>

              <a
                href="#sentiment"
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 transition hover:border-slate-600"
              >
                <p className="text-sm font-semibold text-slate-100">
                  Positive &amp; negative circuits
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Excitatory vs inhibitory flows across categories.
                </p>
              </a>

              <a
                href="#lesions"
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 transition hover:border-slate-600"
              >
                <p className="text-sm font-semibold text-slate-100">
                  Brain trauma
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Neuroplasticity after a subreddit ban (lesion).
                </p>
              </a>

              <a
                href="#functional"
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 transition hover:border-slate-600"
              >
                <p className="text-sm font-semibold text-slate-100">MRI / fMRI</p>
                <p className="mt-1 text-xs text-slate-400">
                  Structural connectome vs functional co-activation networks.
                </p>
              </a>

              <a
                href="#functional"
                className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 transition hover:border-slate-600"
              >
                <p className="text-sm font-semibold text-slate-100">
                  Firing dynamics
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Hubs + firing probability + opacity + “video of firing”.
                </p>
              </a>
            </div>
          </div>

          <h3 className="mt-10 text-2xl font-semibold">Research Questions</h3>

          <div className="mt-6 grid gap-6 md:grid-cols-3">
            {CARD_QUESTIONS.map((q, i) => (
              <article
                key={i}
                className="group relative overflow-hidden rounded-2xl border border-slate-800 bg-gradient-to-br from-slate-900 via-slate-900 to-slate-950 shadow-lg"
              >
                <div
                  className="relative h-32 bg-cover bg-center"
                  style={{ backgroundImage: `url(${RQ_BACKGROUNDS[i]})` }}
                >
                  <div className="absolute inset-0 bg-gradient-to-b from-black/15 via-black/55 to-slate-950/95" />
                </div>

                <div className="p-4 sm:p-5">
                  <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                    Question {i + 1}
                  </p>
                  <p className="mt-2 text-sm font-semibold leading-snug text-slate-50">
                    {q}
                  </p>
                </div>
              </article>
            ))}
          </div>

          <div className="mt-10 md:ml-auto md:max-w-md rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
            <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[color:var(--reddit)]">
              Interactives: controls
            </p>
            <p className="mt-2 text-sm leading-relaxed text-slate-300">
              Click Zoom to view plots more clearly.
            </p>
            <p className="mt-2 text-sm leading-relaxed text-slate-300">
              Drag the white slider knob to track evolution over time.
            </p>
            <p className="mt-2 text-sm leading-relaxed text-slate-300">
              The time slider is draggable: moving it changes which time bin you are viewing, and the visuals update to that snapshot.
            </p>
            <p className="mt-2 text-sm leading-relaxed text-slate-300">
              In the Positive/Negative and Distance comparisons interactives, the Positive/Negative visibility controls switch what edges are shown (positive only, negative only, or both), while the slider steps through time to show how those relationships evolve.
            </p>
          </div>
        </div>
      </section>

      {/* MERGING */}
      <section
        id="merging"
        className="border-t border-slate-800 bg-slate-950 py-10 text-sm text-slate-300"
      >
        <div className="mx-auto max-w-6xl px-6">
          <div className="grid items-start gap-8 lg:grid-cols-[22rem_1fr]">
            <aside className="sticky top-24 z-10 h-fit self-start">
              <h2 className="text-2xl font-semibold text-slate-50">Merging</h2>
              <div className="mt-4">
                <StickyQuestionCard
                  kicker="Guiding question"
                  question="Do our labeled neurons represent the whole brain?"
                  note="Before building “regions”, we test whether the labeled subset behaves like the full Reddit connectome."
                />
              </div>
            </aside>

            <div className="min-w-0">
              <h3 className="text-xl font-semibold text-slate-50">
                Do Our Neurons Represent the Whole Brain?
              </h3>

              <p className="mt-3">
                Any brain atlas is incomplete. Neuroscientists rarely record every neuron
                in the brain. Instead, they rely on partial observations and ask a crucial
                question: does what we see reflect the behavior of the whole system? The
                same question applies here. Only a small fraction of Reddit communities
                come with predefined semantic labels. If these labeled “neurons” are to
                serve as anchors for our Reddit brain, they must faithfully reflect the
                dynamics of the full network.
              </p>

              <p className="mt-3">
                So before trusting this reduced atlas, we ask a simple but fundamental
                question: What did we keep, and what did we leave behind?
              </p>

              {/* ✅ Read more button right after the 2 paragraphs */}
              <div className="mt-4 flex items-center gap-3">
                <button
                  type="button"
                  onClick={() => setShowAtlasMore((v) => !v)}
                  aria-expanded={showAtlasMore}
                  aria-controls="atlas-more"
                  className="inline-flex items-center justify-center rounded-full border border-slate-700 bg-slate-900 px-4 py-2 text-xs font-semibold text-slate-100 shadow hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
                >
                  {showAtlasMore ? "Show less" : "Read more"}
                </button>

                <span className="text-xs text-slate-400">
                  {showAtlasMore
                    ? "Full atlas validation text expanded."
                    : "Expand the full analysis narrative."}
                </span>
              </div>

              {/* ✅ Collapsible remainder */}
              <div
                id="atlas-more"
                className={`mt-5 overflow-hidden transition-[max-height,opacity] duration-500 ease-in-out ${
                  showAtlasMore
                    ? "max-h-[4000px] opacity-100"
                    : "max-h-0 opacity-0"
                }`}
              >
                <h4 className="mt-6 font-semibold text-slate-100">
                  Listening to the Whole Network
                </h4>
                <p className="mt-2">
                  The original Reddit hyperlink dataset captures an enormous variety of
                  signals. Each hyperlink between subreddits carries a rich linguistic
                  fingerprint: length, structure, sentiment, and dozens of psychological
                  indicators derived from LIWC features. Together, these features describe
                  how communities communicate, not just that they are connected.
                </p>

                <p className="mt-3">
                  To understand whether our labeled subset behaves like the full network, we
                  first compare them at this most basic level: feature distributions.
                </p>

                <p className="mt-3">
                  When visualizing the distributions of linguistic, structural, and
                  psychological features across the entire dataset and the subsample, a
                  striking pattern emerges. The central tendencies align. The shapes overlap.
                  The subsample speaks the same “language” as the whole Reddit brain. This
                  suggests that the chosen neurons are not unusual or biased, they participate
                  in communication in ways that are typical of the system at large.
                </p>

                <h4 className="mt-6 font-semibold text-slate-100">What Was Left Out</h4>
                <p className="mt-2">
                  Of course, not everything survives subsampling. The discarded portion of
                  the dataset primarily inhabits the extremes: rare communication styles,
                  highly specialized linguistic patterns, and low-frequency behaviors that
                  sit at the edges of the feature space. These are the long tails, the unusual
                  firing patterns of niche communities or exceptional events. While they are
                  part of Reddit’s richness, they do not define its dominant modes of
                  interaction.
                </p>

                <p className="mt-3">
                  In brain terms, these would be rare neurons firing under specific conditions:
                  important, but not representative of everyday neural dynamics. Our subsample
                  trades completeness for interpretability, capturing the core operating regime
                  of the network rather than its most eccentric outliers.
                </p>

                <h4 className="mt-6 font-semibold text-slate-100">
                  Projecting the Brain Into Low Dimensions
                </h4>
                <p className="mt-2">
                  To move beyond individual features and look at the system as a whole, we turn
                  to dimensionality reduction, an approach commonly used in neuroscience to
                  reveal dominant patterns of activity.
                </p>

                <p className="mt-3">
                  We compute a Principal Component Analysis (PCA) on the full dataset, extracting
                  the main axes along which Reddit’s communication varies. These components define
                  the “neural state space” of the network. Crucially, this space is learned from
                  the entire system, not the subset.
                </p>

                <p className="mt-3">
                  When both the original dataset and the labeled subsample are projected into this
                  shared space, the result is revealing. Along the first three principal components,
                  the subsample occupies the same core regions as the full dataset. It traces the same
                  global structure, the same dominant modes of variation.
                </p>

                <p className="mt-3">
                  What it does not capture are the extremes, the long tails, the rare deviations,
                  the fine-grained peculiarities. In other words, the subsample preserves the main
                  behavior of the Reddit brain, while smoothing away its most idiosyncratic
                  fluctuations.
                </p>

                <h4 className="mt-6 font-semibold text-slate-100">Why This Matters</h4>
                <p className="mt-2">
                  This analysis shows that the labeled subset functions like a valid brain atlas:
                  not exhaustive, but representative. It captures the dominant communication patterns
                  of Reddit while remaining interpretable enough to assign regions, study connectivity,
                  and explore structure–function relationships.
                </p>

                <p className="mt-3">
                  By grounding our model in a subset that reflects the global dynamics of the network,
                  we ensure that the regions we define, and the neurons we place within them, are not
                  artificial constructs, but meaningful abstractions of Reddit’s collective behavior.
                  Only with this confidence can we move forward: from atlas to connectome, from signals
                  to regions, and ultimately, from hyperlinks to brain-like dynamics.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ✅ MOVED HERE: Projecting Reddit onto the Brain (right after Merging), followed by the 3D brain */}
      <section
        id="projection"
        className="border-t border-slate-800 bg-slate-950 pb-10 pt-10 sm:pb-14 sm:pt-14"
      >
        <div className="mx-auto max-w-6xl px-6 pb-4">
          <h2 className="text-2xl font-semibold text-slate-50">
            Projecting Reddit onto the Brain
          </h2>

          <p className="mt-4 max-w-5xl text-sm leading-relaxed text-slate-300">
            We represent the Reddit network by projecting subreddit categories onto the human brain. We first group categories into thematic clusters meaning sets of categories that share similar topics and semantic content. Each cluster embodies a cognitive concept that is known to be associated with specific regions in the brain. These associations follow the semantic brain mapping framework introduced by Huth et al. (2016).
          </p>

          <p className="mt-3 max-w-5xl text-sm leading-relaxed text-slate-300">
            Using the resulting concept to cluster mapping we generate a visualization on the MNI brain template. Each cluster is placed in the brain areas most closely associated with its underlying semantic concept.
          </p>
        </div>

        {/* 3D Brain (moved here so it appears right after the projection text) */}
        <div className="mx-auto max-w-6xl px-6">
          <div className="relative overflow-hidden rounded-2xl border border-slate-800 bg-gradient-to-b from-slate-950 via-slate-900 to-slate-950">
            <div className="relative z-20">
              <Brain3D width="100%" height={brainHeight} />
            </div>

            <div className="pointer-events-none absolute left-4 top-4 z-10 w-[min(92vw,28rem)] max-w-full rounded-2xl border border-slate-700 bg-slate-900/85 p-4 shadow-lg backdrop-blur-md">
              <div className="flex items-center gap-2">
                <div
                  className="h-3 w-3 rounded-full"
                  style={{ background: active?.color ?? "#94A3B8" }}
                />
                <h3 className="truncate text-lg font-semibold">
                  {active?.id || hoverConcept || "Hover a concept"}
                </h3>
              </div>
              <p className="mt-1 text-xs text-slate-400">
                {hoverLabel
                  ? `Subreddit: ${hoverLabel}`
                  : "Move the cursor over a point to see which subreddit and concept it represents."}
              </p>
              <ul className="mt-2 space-y-1">
                {(active?.questions ?? ["—", "—", "—"]).map((q, i) => (
                  <li
                    key={i}
                    className="rounded-md border border-slate-800 bg-slate-900 p-2 text-xs text-slate-200"
                  >
                    {q}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>

        <div className="mx-auto max-w-6xl px-6 py-6">
          {topics.length > 0 ? (
            <div className="mb-4 flex flex-wrap gap-2">
              {topics.map((t) => {
                const isActive = t.id === activeId;
                return (
                  <button
                    key={t.id}
                    onClick={() => setActiveId(isActive ? null : t.id)}
                    className={`inline-flex items-center gap-2 rounded-full px-3 py-1.5 text-xs sm:text-sm transition focus:outline-none focus:ring-2 focus:ring-slate-500 ${
                      isActive
                        ? "bg-slate-900 border border-[color:var(--reddit)]"
                        : "bg-slate-900 border border-slate-700 hover:border-slate-500"
                    }`}
                    title={t.id}
                  >
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{ background: t.color }}
                    />
                    <span className="max-w-[26ch] truncate text-slate-100">
                      {t.id}
                    </span>
                  </button>
                );
              })}
              {activeId && (
                <button
                  onClick={() => setActiveId(null)}
                  className="ml-2 inline-flex items-center rounded-full border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs sm:text-sm text-slate-200 hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
                  title="Clear selection"
                >
                  Reset
                </button>
              )}
            </div>
          ) : null}
        </div>
      </section>

      {/* STRUCTURAL */}
      <section
        id="structural"
        className="border-t border-slate-800 bg-slate-950 py-10 text-sm text-slate-300"
      >
        <div className="mx-auto max-w-6xl px-6">
          <div className="grid items-start gap-8 lg:grid-cols-[22rem_1fr]">
            <aside className="sticky top-24 z-10 h-fit self-start">
              <h2 className="text-2xl font-semibold text-slate-50">Structural</h2>
              <div className="mt-4">
                <StickyQuestionCard
                  question="Do subreddit categories behave like sensory, interneuron, and motor regions based on how they link?"
                  note="We compare in-degree vs out-degree (wiring) and embedding distance (long-range vs local connections)."
                />
              </div>
            </aside>

            <div className="min-w-0">
              <p className="mt-3 max-w-3xl">
                The structural network is built from explicit hyperlinks: who links to whom.
                We classify categories by their in- and out-degree, explore how far they reach
                in embedding space, and identify hubs and wiring motifs that look surprisingly
                neuron-like.
              </p>

              <div className="mt-6 grid gap-6 lg:grid-cols-2">
                <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
                  <p className="mb-2 text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                    Figure 3 – Category in vs out degree
                  </p>
                  <ZoomableImage
                    src="/images/img5.png"
                    alt="Dumbbell plot of category-wise in-degree vs out-degree"
                    className="w-full rounded-lg"
                    onZoom={openLightbox}
                  />
                  <figcaption className="mt-2 text-xs text-slate-400">
                    Categories with many incoming and few outgoing links behave like{" "}
                    <span className="font-semibold">sensory regions</span>, while those
                    with the opposite pattern behave like{" "}
                    <span className="font-semibold">motor regions</span>. Categories close
                    to the diagonal resemble{" "}
                    <span className="font-semibold">interneurons</span> that relay information.
                  </figcaption>
                </figure>

                <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
                  <p className="mb-2 text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                    Figure 4 – “Axon lengths” via embedding distance
                  </p>
                  <ZoomableImage
                    src="/images/img6.png"
                    alt="Histograms of embedding distances between source and target subreddits per category"
                    className="w-full rounded-lg"
                    onZoom={openLightbox}
                  />
                  <figcaption className="mt-2 text-xs text-slate-400">
                    For each source category, we measure how far it reaches in embedding space.
                    Some categories mostly connect to near neighbors, while others regularly jump
                    to distant topics, acting as long-range integrators.
                  </figcaption>
                </figure>
              </div>

              <div className="mt-6 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
                <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                  Neuron types (framing)
                </p>
                <p className="mt-2 text-sm text-slate-300">
                  There are many different types of neurons in the brain, each playing specific roles.
                  Here we test whether we can classify subreddit categories into similar “types” based
                  on how they send and receive links, and how far they reach across semantic space.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* SENTIMENT */}
      <section
        id="sentiment"
        className="border-t border-slate-800 bg-slate-950 py-10 text-sm text-slate-300"
      >
        <div className="mx-auto max-w-6xl px-6">
          <h2 className="text-2xl font-semibold text-slate-50">
            Positive &amp; Negative Circuits
          </h2>

          <p className="mt-3 max-w-4xl">
            Hyperlink connections with positive or neutral sentiment can be interpreted as
            supportive interactions between subreddits, analogous to excitatory neurons in
            the brain. In contrast, hyperlink connections with negative sentiment represent
            unsupportive or antagonistic interactions, similar to inhibitory neurons that
            suppress activity in their targets. In biological neural systems, a balance
            between excitation and inhibition is essential for stable and flexible function.
          </p>

          <p className="mt-3 max-w-4xl">
            Some regions mostly excite one another, others inhibit each other, and many have
            a mix of both. We recreate this “E/I balance” idea in the Reddit brain and ask:
            who tends to excite others, who tends to inhibit, and where do conflicts cluster?
          </p>

          <div className="mt-6 grid gap-6 lg:grid-cols-2">
            <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
              <p className="mb-2 text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                Figure 8 – Sentiment received by categories
              </p>
              <ZoomableImage
                src="/images/img2.png"
                alt="Positive vs negative sentiment for target categories"
                className="w-full rounded-lg"
                onZoom={openLightbox}
              />
              <figcaption className="mt-2 text-xs text-slate-400">
                Two of the top sources of inhibition are also top recipients, and “News &amp; Politics”
                receives the most negativity overall.
              </figcaption>
            </figure>

            <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
              <p className="mb-2 text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                Figure 9 – Sentiment sent by categories
              </p>
              <ZoomableImage
                src="/images/img3.png"
                alt="Positive vs negative sentiment for source categories"
                className="w-full rounded-lg"
                onZoom={openLightbox}
              />
              <figcaption className="mt-2 text-xs text-slate-400">
                “Funny/Memes”, “History &amp; Culture”, and “Philosophy/Religion/Spirituality” show up as
                strong negativity broadcasters — inhibitory hubs in the emotional network.
              </figcaption>
            </figure>
          </div>

          <div className="mt-8 grid gap-6 lg:grid-cols-2">
            <div className="lg:col-span-2">
              <h3 className="text-xl font-semibold text-slate-50">
                Mapping Individual Relationships: Reddit Fluorescent Cell Culture
              </h3>
            </div>

            <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
              <p className="mb-2 text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                Interactive – Positive/Negative visualization
              </p>
              <ZoomableIframe
                src="/positive-negative/pos_neg_visualization/index.html"
                title="Positive/Negative visualization"
                onZoom={openIframe}
              />
              <figcaption className="mt-2 text-xs text-slate-400">
                Embedded interactive view from{" "}
                <span className="font-mono">pos_neg_visualization</span>.
              </figcaption>
            </figure>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
              <p className="text-sm leading-relaxed text-slate-300">
                In this visualization, we examine the axons projecting from every source category. Source categories can be selected from the menu.
              </p>
              <p className="mt-4 text-sm leading-relaxed text-slate-300">
                This is like a conflict atlas; negativity is indicated by the red arrows in binary mode, or the warm tones in heat map mode. See which conflicts surprise you! For example, we see a low proportion of positivity (~60) between ‘News and Politics’ and ‘Music’. What could have happened there? Is music inherently political?
              </p>
            </div>

            <div className="lg:col-span-2">
              <h3 className="text-xl font-semibold text-slate-50">
                Embedding Distances: Mapping Axon Lengths
              </h3>
              <p className="mt-3 max-w-4xl text-sm leading-relaxed text-slate-300">
                Brains are three-dimensional structures, and neurons are located in different areas, often organized by function. There are axons of all lengths, from long range projection axons spanning the entire brain, to short range axons used for local processing. Let’s add distance information into our data visualization. For this, we can use the embeddings data. Subreddits with similar embeddings have similar users. So, by calculating the average embedding distance between categories, we can see how similar or dissimilar the users in categories are.
              </p>
              <p className="mt-4 max-w-4xl text-sm leading-relaxed text-slate-300">
                Unfortunately, it is difficult to represent this information faithfully in the 2D node graphs due to the high dimensionality of the embeddings. Therefore, for this next analysis we are going to “explode” our node graphs, and lay out every connection separately next to each other in parallel to better compare embedding distances between categories. This is like cutting out every axon in the brain and comparing them separately. The menu allows toggling by source category.
              </p>
            </div>

            <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
              <p className="mb-2 text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                Interactive – Distance comparisons
              </p>
              <ZoomableIframe
                src="/positive-negative/distance_comparisons/index.html"
                title="Distance comparisons"
                onZoom={openIframe}
              />
              <figcaption className="mt-2 text-xs text-slate-400">
                Embedded interactive view from{" "}
                <span className="font-mono">distance_comparisons</span>.
              </figcaption>
            </figure>

            <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
              <p className="text-sm leading-relaxed text-slate-300">
                The embedding distance between ‘Sciences and Engineering’ source and ‘Sports and Games’ target is the largest for that source. Is this a sign we EPFL types don’t get out enough to do sport? Interestingly, the user demographics for ‘Psychedelics/Drugs/Hallucinogens’ are quite similar to ‘Relationships and Sex’. Are the people on Reddit giving relationship advice high? Use the interactive visualizer to see which embedding distances surprise you.
              </p>

              <p className="mt-4 text-sm leading-relaxed text-slate-300">
                We can visualize some unequal relationships where one category is more interested than the other. For example, ‘Philosophy, Religion and Spirituality’ interacted with ‘Business, Finance and Crypto’ 88 times, but only received 5 hyperlinks back. It seems that cryptocurrency people are not very spiritual.
              </p>

              <p className="mt-4 text-sm leading-relaxed text-slate-300">
                From a neuroscience perspective, we’re visualizing where the short-range and long-range axonal projections are in the brain, and whether they are positive or negative. On the right part of the visualization we plot the proportion of positive sentiment against embedding distance. Are longer embedding distances correlated with more negativity (i.e. are long axons correlated with negativity)?
              </p>

              <p className="mt-4 text-sm leading-relaxed text-slate-300">
                For example, we see that ‘Technology’ as a source has the strongest negative correlation (r=0.97, p=5.9e-05) between positive sentiment proportion and embedding distance. This corresponds to the left visual, where it gets progressively more dominated by negative links lower down. This means that the users of ‘Technology’ tend to play nice with people who are similar to them in the embedding space, and attack people who are very different. We see that this neuroscience analogy, “how long are the inhibitory neurons?”, gives us an interesting insight into social interaction, on how well dissimilar groups of people can get along.
              </p>
            </div>

            <div className="lg:col-span-2">
              <h3 className="text-xl font-semibold text-slate-50">
                Positive and Negative Hubs
              </h3>

              <p className="mt-3 max-w-4xl text-sm leading-relaxed text-slate-300">
                Lastly, we apply another neuroscience-inspired technique: identifying hubs. In the brain, hubs of high degree connect distant networks and enable efficient information transfer. Can we observe the same effect in the Reddit brain?
              </p>

              <p className="mt-4 max-w-4xl text-sm leading-relaxed text-slate-300">
                A method used in connectomics is to identify the nodes with the highest degree, remove them, and observe how quickly the network breaks apart. This indicates the nodes the most important to the network, as well as how resilient the network is to attack.
              </p>

              <p className="mt-4 max-w-4xl text-sm leading-relaxed text-slate-300">
                In the following visualizations, we split up the network into a positive and negative node graph. Each edge has a minimum of 10 connections to avoid rare incidental links. We then plot how the average clustering coefficient changes as nodes are removed.
              </p>

              <p className="mt-4 max-w-4xl text-sm leading-relaxed text-slate-300">
                The difference between the green/red plots and the grey plot is the order of node removal. The grey plot shows how quickly the network breaks down when nodes are removed at random. The colored plots show what happens when nodes are removed in order of highest hub first. To explain better, imagine destroying cell phone towers. Knocking out random towers causes minor disruption, but targeting the biggest ones first quickly fragments the network because so many phones depend on them.
              </p>
            </div>

            <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4 lg:col-span-1">
              <p className="mb-2 text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                Interactive – Positive hub visualization
              </p>
              <ZoomableIframe
                src="/positive-negative/positive_hub_visualization/viewer.html"
                title="Positive hub visualization"
                onZoom={openIframe}
              />
              <figcaption className="mt-2 text-xs text-slate-400">
                Embedded interactive view from{" "}
                <span className="font-mono">positive_hub_visualization</span>.
              </figcaption>
            </figure>

            <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4 lg:col-span-1">
              <p className="mb-2 text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                Interactive – Negative hub visualization
              </p>
              <ZoomableIframe
                src="/positive-negative/negative_hub_visualization/viewer.html"
                title="Negative hub visualization"
                onZoom={openIframe}
              />
              <figcaption className="mt-2 text-xs text-slate-400">
                Embedded interactive view from{" "}
                <span className="font-mono">negative_hub_visualization</span>.
              </figcaption>
            </figure>

            <div className="lg:col-span-2 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
              <p className="text-sm leading-relaxed text-slate-300">
                In the positive network, the largest hubs are Business, Finance and Crypto, Funny/Memes, and Technology. Being a positive hub has nothing to do with sentiment proportion; rather, through sheer volume of interactions, these categories keep the positive network connected.
              </p>
              <p className="mt-4 text-sm leading-relaxed text-slate-300">
                In the negative network, Funny/Memes, Technology, and News and Politics dominate. The steepness of the red curve and the large gap between it and the grey curve indicate that Reddit’s negative sentiment is highly hub-dependent, with the outsized influence of a few highly connected communities. Once a few key categories are removed, the negative network rapidly collapses. This contrasts with the positive network, which degrades more gradually; this indicates that positivity is more distributed and resilient.
              </p>
              <p className="mt-4 text-sm leading-relaxed text-slate-300">
                Taken together, this neuroscience-inspired analysis suggests that large-scale online negativity is not evenly distributed across communities. Instead, it is amplified by a small number of influential hubs. From a network perspective, this provides a theoretical strategy for mitigating negativity efficiently: target the hubs, and the system breaks down quickly.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* LESIONS (LESSON PART) */}
      <section
        id="lesions"
        className="border-t border-slate-800 bg-slate-950 py-10 text-sm text-slate-300"
      >
        <div className="mx-auto max-w-6xl px-6">
          <h2 className="text-2xl font-semibold text-slate-50">Lesions</h2>

          <div className="mt-6 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
            <p className="mt-0 text-sm leading-relaxed text-slate-300">
              On June 10, 2015, Reddit banned five large and highly active subreddits known for hosting problematic content. This intervention abruptly removed major hubs from the platform’s interaction network, creating a natural experiment to examine how collective discourse reorganizes following a structural disruption.
            </p>

            <div className="mt-5 mx-auto max-w-3xl">
              <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
                <ZoomableImage
                  src="/images/lession2.jpeg"
                  alt="Lesson figure 2"
                  className="w-full rounded-lg"
                  onZoom={openLightbox}
                />
              </figure>
            </div>

            <p className="mt-4 text-sm leading-relaxed text-slate-300">
              We conceptualize this event as a lesion in the collective social brain. In biological neural systems, lesions disrupt coordinated activity across distributed regions. Rather than focusing on individual users or subreddits, this framework treats Reddit as an integrated system whose global state can shift in response to localized damage.
            </p>

            <p className="mt-4 text-sm leading-relaxed text-slate-300">
              To ensure that system-level effects were properly captured, we first tested whether posting activity differed before and after the ban and found a significant increase in post volume following the intervention. To account for this change, we analyzed daily-aggregated linguistic and psychological features before and after the ban. Aggregation at the daily level controls for post-volume differences across periods and enables a fair comparison of network-wide patterns of affect, cognition, social orientation, and discourse style.
            </p>

            <div className="mt-5 flex items-center gap-3">
              <button
                type="button"
                onClick={() => setShowLessonMore((v) => !v)}
                aria-expanded={showLessonMore}
                aria-controls="lesson-more"
                className="inline-flex items-center justify-center rounded-full border border-slate-700 bg-slate-900 px-4 py-2 text-xs font-semibold text-slate-100 shadow hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
              >
                {showLessonMore ? "Show less" : "Read more"}
              </button>
              <span className="text-xs text-slate-400">
                {showLessonMore
                  ? "Full lesion analysis expanded."
                  : "Expand the full lesion analysis narrative."}
              </span>
            </div>

            {/* Collapsible remainder */}
            <div
              id="lesson-more"
              className={`mt-5 overflow-hidden transition-[max-height,opacity] duration-500 ease-in-out ${
                showLessonMore
                  ? "max-h-[12000px] opacity-100"
                  : "max-h-0 opacity-0"
              }`}
            >
              <div className="mt-6 grid gap-6 lg:grid-cols-[22rem_1fr] items-start">
                <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
                  <ZoomableImage
                    src="/images/lession1.jpeg"
                    alt="Lesson figure 1"
                    className="w-full rounded-lg"
                    onZoom={openLightbox}
                  />
                </figure>

                <div className="min-w-0">
                  <p className="mt-0 text-sm leading-relaxed text-slate-300">
                    To assess whether the network-level cognitive–emotional profile changed as a whole, we conducted a multivariate analysis of variance (MANOVA) on the daily-aggregated feature values, using period (before vs. after the ban) as the grouping variable. MANOVA evaluates whether the joint distribution of all features differs between periods while accounting for correlations among them; a significant result indicates a coordinated shift across multiple psychological dimensions rather than isolated changes in individual features.
                  </p>

                  <p className="mt-4 text-sm leading-relaxed text-slate-300">
                    The MANOVA revealed a significant systemic change in the network’s psychological profile following the ban (Pillai’s trace = 0.18, F(6, 1210) = 45.31, p &lt; .001).
                  </p>

                  <p className="mt-4 text-sm leading-relaxed text-slate-300">
                    To identify which specific features were affected by the ban and in what direction, we conducted univariate Welch’s t-tests on each daily-aggregated feature. This approach yields the mean change, t-statistic, and p-value for each feature, allowing us to interpret the psychological and linguistic dimensions of the shift in detail.
                  </p>
                </div>
              </div>

              <div className="mt-6 overflow-hidden rounded-2xl border border-slate-800 bg-slate-900">
                <div className="overflow-x-auto">
                  <table className="min-w-full text-left text-xs sm:text-sm">
                    <thead className="bg-slate-950/60 text-slate-200">
                      <tr>
                        <th className="px-4 py-3">Feature</th>
                        <th className="px-4 py-3">Mean Change (After − Before)</th>
                        <th className="px-4 py-3">p-value</th>
                        <th className="px-4 py-3">Direction</th>
                        <th className="px-4 py-3">Interpretation</th>
                        <th className="px-4 py-3">Collective Meaning</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800 text-slate-300">
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          VADER_Compound
                        </td>
                        <td className="px-4 py-3">−0.0159</td>
                        <td className="px-4 py-3">&lt; 1e-17</td>
                        <td className="px-4 py-3">↓</td>
                        <td className="px-4 py-3">
                          Overall sentiment became more negative
                        </td>
                        <td className="px-4 py-3">
                          Increased emotional negativity
                        </td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          LIWC_Negemo
                        </td>
                        <td className="px-4 py-3">+0.00063</td>
                        <td className="px-4 py-3">&lt; 1e-10</td>
                        <td className="px-4 py-3">↑</td>
                        <td className="px-4 py-3">
                          More negative emotional language
                        </td>
                        <td className="px-4 py-3">
                          Heightened emotional intensity
                        </td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          LIWC_Anger
                        </td>
                        <td className="px-4 py-3">+0.00039</td>
                        <td className="px-4 py-3">&lt; 1e-7</td>
                        <td className="px-4 py-3">↑</td>
                        <td className="px-4 py-3">
                          Increased expressions of anger
                        </td>
                        <td className="px-4 py-3">
                          Grievance and hostility
                        </td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          LIWC_Anx
                        </td>
                        <td className="px-4 py-3">+0.00008</td>
                        <td className="px-4 py-3">0.0013</td>
                        <td className="px-4 py-3">↑</td>
                        <td className="px-4 py-3">
                          More anxiety-related language
                        </td>
                        <td className="px-4 py-3">
                          Perceived threat / uncertainty
                        </td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          LIWC_CogMech
                        </td>
                        <td className="px-4 py-3">−0.00239</td>
                        <td className="px-4 py-3">&lt; 1e-20</td>
                        <td className="px-4 py-3">↓</td>
                        <td className="px-4 py-3">
                          Reduced cognitive processing language
                        </td>
                        <td className="px-4 py-3">
                          Less deliberative reasoning
                        </td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          LIWC_Insight
                        </td>
                        <td className="px-4 py-3">−0.00116</td>
                        <td className="px-4 py-3">&lt; 1e-35</td>
                        <td className="px-4 py-3">↓</td>
                        <td className="px-4 py-3">
                          Fewer reflective / insight terms
                        </td>
                        <td className="px-4 py-3">
                          Reduced self-reflection
                        </td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          LIWC_Tentat
                        </td>
                        <td className="px-4 py-3">−0.00093</td>
                        <td className="px-4 py-3">&lt; 1e-28</td>
                        <td className="px-4 py-3">↓</td>
                        <td className="px-4 py-3">
                          Less tentative language
                        </td>
                        <td className="px-4 py-3">
                          Decreased nuance / openness
                        </td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          LIWC_Certain
                        </td>
                        <td className="px-4 py-3">+0.00021</td>
                        <td className="px-4 py-3">&lt; 1e-4</td>
                        <td className="px-4 py-3">↑</td>
                        <td className="px-4 py-3">
                          More certainty and absolutist framing
                        </td>
                        <td className="px-4 py-3">Cognitive rigidity</td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          LIWC_They
                        </td>
                        <td className="px-4 py-3">+0.00026</td>
                        <td className="px-4 py-3">&lt; 1e-13</td>
                        <td className="px-4 py-3">↑</td>
                        <td className="px-4 py-3">
                          Increased out-group references
                        </td>
                        <td className="px-4 py-3">
                          Stronger us-vs-them framing
                        </td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          LIWC_You
                        </td>
                        <td className="px-4 py-3">−0.00019</td>
                        <td className="px-4 py-3">&lt; 1e-4</td>
                        <td className="px-4 py-3">↓</td>
                        <td className="px-4 py-3">
                          Fewer direct addresses
                        </td>
                        <td className="px-4 py-3">
                          Reduced interpersonal engagement
                        </td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          LIWC_We
                        </td>
                        <td className="px-4 py-3">−0.00003</td>
                        <td className="px-4 py-3">0.58 (ns)</td>
                        <td className="px-4 py-3">≈</td>
                        <td className="px-4 py-3">
                          No change in inclusive language
                        </td>
                        <td className="px-4 py-3">
                          No increase in group solidarity
                        </td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          Readability_index
                        </td>
                        <td className="px-4 py-3">+0.48</td>
                        <td className="px-4 py-3">&lt; 1e-5</td>
                        <td className="px-4 py-3">↑</td>
                        <td className="px-4 py-3">
                          Higher linguistic complexity
                        </td>
                        <td className="px-4 py-3">
                          More argumentative discourse
                        </td>
                      </tr>
                      <tr>
                        <td className="px-4 py-3 font-semibold text-slate-100">
                          Avg_words_per_sentence
                        </td>
                        <td className="px-4 py-3">+0.84</td>
                        <td className="px-4 py-3">&lt; 1e-4</td>
                        <td className="px-4 py-3">↑</td>
                        <td className="px-4 py-3">Longer sentences</td>
                        <td className="px-4 py-3">
                          Increased rhetorical elaboration
                        </td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </div>

              <p className="mt-6 text-sm leading-relaxed text-slate-300">
                Sentiment and affect. Overall sentiment became more negative, with decreases in VADER Compound scores and increases in negative emotion and anger, indicating a more emotionally charged discourse.
              </p>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                Cognitive style. Insight, cognitive processing, and tentative language decreased, while certainty increased, reflecting reduced deliberation and greater cognitive rigidity.
              </p>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                Social orientation. References to out-groups (They) increased, direct address (You) decreased, and inclusive language (We) showed no significant change, suggesting a shift toward adversarial framing without increased group cohesion.
              </p>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                Discourse complexity. Readability and average sentence length increased, indicating more elaborated and argumentative posts.
              </p>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                Collectively, these patterns suggest that the ban functioned as a coordinated disruption in the network’s social brain.
              </p>

              <p className="mt-6 text-sm font-semibold text-slate-100">
                Conclusion
              </p>
              <p className="mt-2 text-sm leading-relaxed text-slate-300">
                In summary, removing major hubs from the Reddit network was associated with systemic changes in emotional, cognitive and social language patterns. Discourse became more negative, more certain, more focused on out-groups, and linguistically more complex, indicating a coordinated shift in the network’s collective cognitive–emotional state.
              </p>
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                However, because this study relies on a natural experiment, we cannot fully control for external or concurrent factors that may have influenced discourse during the same period. As a result, while the timing and scale of the observed changes are consistent with the ban acting as a network-level disruption, we cannot guarantee that these effects were exclusively caused by the intervention.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* FUNCTIONAL MAPPING */}
      <section
        id="functional"
        className="border-t border-slate-800 bg-slate-950 pb-10 pt-10 sm:pb-14 sm:pt-14"
      >
        <div className="mx-auto max-w-6xl px-6 pb-4">
          <h2 className="text-3xl font-semibold tracking-tight">Functional Mapping</h2>

          <p className="mt-3 max-w-4xl text-sm text-slate-300 sm:text-base">
            In neuroscience, it’s useful to separate{" "}
            <span className="font-semibold text-slate-200">structural connectivity</span>{" "}
            (the physical wiring inferred from MRI-based tractography) from{" "}
            <span className="font-semibold text-slate-200">functional connectivity</span>{" "}
            (regions whose activity rises and falls together over time in fMRI). A common
            way to quantify functional connectivity is the{" "}
            <span className="font-semibold text-slate-200">Pearson correlation</span> between
            two activity time series, producing a “functional connectome” that can differ
            from the structural one. We mirror that idea on Reddit:{" "}
            <span className="font-semibold text-slate-200">hyperlinks</span> define the
            structural connectome (who explicitly connects to whom), while{" "}
            <span className="font-semibold text-slate-200">correlations</span> between
            time-binned LIWC-based signals define functional connectivity (who evolves together),
            even when two subreddits never link directly.
          </p>

          {/* ✅ Keep the FC difference interactive here */}
          <div className="mt-6 grid gap-6 lg:grid-cols-2">
            <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4 lg:col-span-2">
              <p className="mb-2 text-center text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                Interactive – Functional connectivity difference
              </p>

              <div className="mx-auto max-w-5xl">
                <ZoomableIframe
                  src="/functional_connectivity_difference.html"
                  title="Functional connectivity difference"
                  onZoom={openIframe}
                />
              </div>
            </figure>
          </div>
        </div>

        <div className="mx-auto max-w-6xl px-6">
          <div className="mt-10 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
            <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[color:var(--reddit)]">
              The Reddit Brain: Turning Links into Neural Signals
            </p>

            <p className="mt-3 text-sm leading-relaxed text-slate-300">
              In our framework, every subreddit is a neuron in a vast digital ecosystem.
              When one subreddit links to another, information jumps the gap; but the
              hyperlink is only the wiring.
            </p>

            <p className="mt-3 text-sm leading-relaxed text-slate-300">
              The real signal lives in the post behind it. Each linked post carries a
              payload of features: linguistic style, emotional tone, temporal framing,
              social context, and more. As links accumulate, they form a time-varying
              activation trace. With more than 80 features per post each subreddit’s
              neural activity would be high dimensional comprising one temporal signal
              per feature.
            </p>

            <p className="mt-3 text-sm leading-relaxed text-slate-300">
              However not all neurons qualify for this type of analysis. Some fire once
              and vanish while others keep sparking and we are interested in the latter
              type of subreddit that continues to create hyperlinks in the network and
              therefore transmit information. Silent neurons are not suitable.
            </p>

            <p className="mt-3 text-sm leading-relaxed text-slate-300">
              So our first filter is connectivity. For each subreddit we compute the
              total hyperlink volume incoming plus outgoing. However, connectivity is
              only one metric we are interested in because signals live in time. Even
              when a subreddit is highly connected to the rest of the network it can
              still fire in bursts and leave silent periods that break temporal continuity.
              To address this issue we define the Time Horizon as the interval from the
              earliest to the latest hyperlink and we treat each link as a timestamped
              observation. Within this Time Horizon which spans the full duration of the
              dataset from 2014 to 2017 we aim to capture all patterns that emerged over
              this period and ensure that two requirements are satisfied.
            </p>

            <ul className="mt-3 list-disc pl-6 text-sm text-slate-300 space-y-1">
              <li>Completeness meaning there are no empty bins.</li>
              <li>Eligibility meaning a sufficient number of subreddits survive the filtering</li>
            </ul>

            <p className="mt-3 text-sm leading-relaxed text-slate-300">
              We then choose the smallest time bin that preserves the most continuous signals.
            </p>

            <p className="mt-6 text-xs font-semibold uppercase tracking-[0.2em] text-[color:var(--reddit)]">
              CONNECTIVITY FILTER – MOST SYNAPTICALLY ACTIVE SUBREDDITS
            </p>

            {/* ✅ UPDATED: Bin selection + Connectivity filter images side-by-side */}
            <div className="mt-4 grid gap-6 lg:grid-cols-2 items-start">
              <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
                <p className="mb-2 text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                  Bin selection – continuity vs coverage
                </p>
                <ZoomableImage
                  src="/bin_continuity_analysis.png"
                  alt="Bin continuity analysis: completeness and eligibility across time bins"
                  className="w-full rounded-lg"
                  onZoom={openLightbox}
                />
                <figcaption className="mt-2 text-xs text-slate-400">
                  We evaluate multiple bin sizes, balancing continuity (few gaps) and how many
                  subreddits remain analyzable.
                </figcaption>
              </figure>

              <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
                <ZoomableImage
                  src="/top_subreddits_hyperlinks.png"
                  alt="Top subreddits by total hyperlink volume (incoming + outgoing)"
                  className="w-full rounded-lg"
                  onZoom={openLightbox}
                />
              </figure>
            </div>

            <div className="mt-4 rounded-2xl border border-slate-800 bg-slate-900/60 p-5">
              <p className="text-sm leading-relaxed text-slate-300">
                We rank subreddits by total hyperlink volume (incoming + outgoing) and keep
                the most synaptically active communities, ensuring our time-series analysis
                focuses on neurons that keep firing.
              </p>
            </div>

            <div className="mt-6 rounded-2xl border border-slate-800 bg-slate-900 p-5">
              <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                Result
              </p>
              <p className="mt-2 text-sm text-slate-300">
                The winner is <span className="font-semibold text-slate-100">1 month</span>: stable, continuous, and still granular.
              </p>
            </div>

            <p className="mt-6 text-sm leading-relaxed text-slate-300">
              As mentioned above, one last hurdle is dimensionality. If we tracked every LIWC feature for each subreddit separately we would end up with dozens of partially overlapping time series per community. Each signal would be narrowly focused on a single feature and would miss the broader picture because meaningful dynamics often emerge only when related features are aggregated within the same psychological domain. For example the features LIWC_Affect, LIWC_Posemo, LIWC_Negemo, LIWC_Anx, LIWC_Anger, LIWC_Sad, all describe affect and emotion Instead of treating each of them as an independent signal we group them into one more informative composite signal called Affective and Emotional.
            </p>

            <p className="mt-3 text-sm leading-relaxed text-slate-300">
              This is the motivation for our feature reduction step. We cluster LIWC features that are topically related and plausibly reflect coherent neurological states, compressing the high dimensional LIWC space into six functional signals. Together these signals form our proxy for the neural activity of a subreddit and they are the basis for constructing the functional connectome.
            </p>

            <ul className="mt-4 grid grid-cols-1 gap-2 sm:grid-cols-2 text-sm text-slate-300">
              <li className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-2">
                Social &amp; Self-Reference
              </li>
              <li className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-2">
                Affective &amp; Emotional
              </li>
              <li className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-2">
                Cognitive Control &amp; Reasoning
              </li>
              <li className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-2">
                Temporal Perspective
              </li>
              <li className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-2">
                Somatic &amp; Perceptual
              </li>
              <li className="rounded-lg border border-slate-800 bg-slate-900 px-3 py-2">
                Spatial &amp; Motion
              </li>
            </ul>

            <p className="mt-6 text-sm leading-relaxed text-slate-300">
              The interactive tool below lets you explore the evolution of these signals for two randomly sampled subreddits. You can select which signal to display from the six defined above.
            </p>

            <figure className="mt-6 rounded-2xl border border-slate-800 bg-slate-900 p-4">
              <p className="mb-2 text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                Interactive – Cluster time-series explorer
              </p>
              <ZoomableIframe
                src="/interactive_cluster_time_series.html"
                title="Interactive cluster time series"
                onZoom={openIframe}
              />
              <figcaption className="mt-2 text-xs text-slate-400">
                Embedded from{" "}
                <span className="font-mono">public/interactive_cluster_time_series.html</span>.
              </figcaption>
            </figure>
          </div>

          <div className="mt-8">
            <figure className="rounded-2xl border border-slate-800 bg-slate-900 p-4">
              <p className="mb-2 text-xs uppercase tracking-[0.2em] text-[color:var(--reddit)]">
                Interactive – Functional connectivity
              </p>
              <ZoomableIframe
                src="/functional_connectivity_interactive.html"
                title="Functional connectivity"
                onZoom={openIframe}
              />
              <figcaption className="mt-2 text-xs text-slate-400">
                Embedded interactive view from{" "}
                <span className="font-mono">functional_connectivity_interactive.html</span>.
              </figcaption>
            </figure>
          </div>

          <div className="mt-8 rounded-2xl border border-slate-800 bg-slate-900/60 p-6">
            <p className="text-xs font-semibold uppercase tracking-[0.2em] text-[color:var(--reddit)]">
              The punchline: wiring vs rhythm
            </p>

            <p className="mt-3 text-sm leading-relaxed text-slate-300">
              Where do we stand now? We have extracted six functional signals for each subreddit as a proxy for its neural activity. For each signal we compute temporal correlations across the selected subreddits to build one functional connectome per signal and study which subreddits co-evolve over time (using Spearman rather than Pearson to avoid strict distributional assumptions and accounting for time series autocorrelation).
            </p>

            <div className="mt-5 flex items-center gap-3">
              <button
                type="button"
                onClick={() => setShowPunchlineMore((v) => !v)}
                aria-expanded={showPunchlineMore}
                aria-controls="punchline-more"
                className="inline-flex items-center justify-center rounded-full border border-slate-700 bg-slate-900 px-4 py-2 text-xs font-semibold text-slate-100 shadow hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
              >
                {showPunchlineMore ? "Show less" : "Read more"}
              </button>

              <span className="text-xs text-slate-400">
                {showPunchlineMore
                  ? "Full wiring vs rhythm text expanded."
                  : "Expand the full conclusion narrative."}
              </span>
            </div>

            <div
              id="punchline-more"
              className={`mt-5 overflow-hidden transition-[max-height,opacity] duration-500 ease-in-out ${
                showPunchlineMore
                  ? "max-h-[8000px] opacity-100"
                  : "max-h-0 opacity-0"
              }`}
            >
              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                The two plots below show the results from two perspectives. The left plot displays the functional connectomes with significant positive and negative links and lets you identify subreddits by hovering. Some functional links overlap with structural hyperlinks which can bias interpretation. The second plot removes this overlap by visualizing functional minus structural connectivity to isolate purely functional links between subreddits that never directly connect but still evolve similarly.
              </p>

              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                This addresses a key question. Is Reddit simply a collection of isolated communities linked only by explicit interactions or a cohesive system shaped by shared information currents? By answering this we gain insights into:
              </p>

              <ul className="mt-3 list-disc space-y-2 pl-6 text-sm text-slate-300">
                <li>
                  <span className="font-semibold text-slate-100">
                    Discovering collective resonance
                  </span>{" "}
                  Functional only links show how major events and cultural shifts can synchronize distant subreddits without direct communication. Even opposing communities may display similar emotional spikes because they react to the same external stimulus.
                </li>
                <li>
                  <span className="font-semibold text-slate-100">
                    Identifying hidden functional networks
                  </span>{" "}
                  Like intrinsic brain networks Reddit may contain clusters of subreddits that evolve similarly. By focusing on links present in functional but not structural connectivity we reveal communities that behave alike even without explicit interaction.
                </li>
                <li>
                  <span className="font-semibold text-slate-100">
                    Testing network resilience
                  </span>{" "}
                  Comparing structural and functional connectivity indicates robustness. If FC closely follows hyperlinks the system is fragile because removing links breaks synchrony. If FC extends beyond hyperlinks the system is more resilient because shared dynamics persist even when structural paths are absent.
                </li>
              </ul>

              <p className="mt-3 text-sm leading-relaxed text-slate-300">
                Overall we turn subreddit activity into six “neural” signals and connect communities by how their signals rise and fall together over time. By subtracting hyperlinks we strip away who talks to whom and reveal who moves together anyway showing whether Reddit is a set of isolated islands or a single organism pulsing with shared information currents.
              </p>
            </div>
          </div>
        </div>
      </section>

      {/* DATA & METHODS */}
      <section
        id="data"
        className="border-t border-slate-800 bg-slate-950 py-10 text-sm text-slate-400"
      >
        <div className="mx-auto max-w-6xl px-6">
          <h2 className="text-2xl font-semibold text-slate-50">Data &amp; Methods</h2>
          <p className="mt-3 max-w-3xl">
            We combine multiple public datasets and several preprocessing steps to construct the Reddit brain.
            Below is a high-level overview of the pipeline that underlies all the visualizations above.
          </p>

          <ol className="mt-4 list-decimal list-inside space-y-2">
            <li>
              <span className="font-semibold text-slate-200">Hyperlinks.</span>{" "}
              Concatenate title and body hyperlink datasets into a single set of edges between source and target subreddits.
            </li>
            <li>
              <span className="font-semibold text-slate-200">Category mapping.</span>{" "}
              Merge in subreddit categories from an external taxonomy; keep only subreddits with a dominant category and discard ambiguous cases.
            </li>
            <li>
              <span className="font-semibold text-slate-200">Filtered structural network.</span>{" "}
              Retain only edges where both endpoints have valid categories, obtaining the core structural graph used in our analyses.
            </li>
            <li>
              <span className="font-semibold text-slate-200">Subreddit embeddings.</span>{" "}
              Load 300-dimensional subreddit embeddings and compute cosine distances for each hyperlink, interpreting them as “axon lengths”.
            </li>
            <li>
              <span className="font-semibold text-slate-200">Time-series construction.</span>{" "}
              Bin activity monthly and select subreddits whose time series are continuous enough for analysis.
            </li>
            <li>
              <span className="font-semibold text-slate-200">Functional networks.</span>{" "}
              Aggregate features-based features (Affect, Social, CogMech, Bio, Achiev, Time) by category and compute correlations.
            </li>
            <li>
              <span className="font-semibold text-slate-200">Sentiment layer.</span>{" "}
              Use sentiment labels on hyperlinks to build positive and negative circuits between categories.
            </li>
          </ol>

          <p className="mt-6 max-w-3xl">
            All figures on this page are generated from our analysis notebooks and exported as static assets for this front-end.
          </p>
        </div>
      </section>

      {/* IFRAME Lightbox */}
      {iframeBox ? (
        <div
          className="fixed inset-0 z-[110] flex items-center justify-center bg-black/80 p-4"
          onClick={closeIframe}
          role="dialog"
          aria-modal="true"
        >
          <div
            className="relative w-full max-w-6xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="truncate text-sm text-slate-200">{iframeBox.title}</div>
              <div className="flex items-center gap-2">
                <a
                  href={iframeBox.src}
                  target="_blank"
                  rel="noreferrer"
                  className="rounded-full border border-slate-700 bg-slate-950/80 px-3 py-1 text-xs text-slate-100 hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
                  title="Open in new tab"
                >
                  Open
                </a>
                <button
                  type="button"
                  onClick={closeIframe}
                  className="rounded-full border border-slate-700 bg-slate-950/80 px-3 py-1 text-xs text-slate-100 hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
                  title="Close (Esc)"
                >
                  Close
                </button>
              </div>
            </div>

            <div className="h-[85vh] w-full overflow-hidden rounded-2xl border border-slate-700 bg-slate-950">
              <iframe
                src={iframeBox.src}
                title={iframeBox.title}
                className="h-full w-full"
                allowFullScreen
              />
            </div>

            <div className="mt-2 text-xs text-slate-400">
              Tip: Press Esc to close • Use Open for a dedicated tab
            </div>
          </div>
        </div>
      ) : null}

      {/* IMAGE Lightbox */}
      {lightbox ? (
        <div
          className="fixed inset-0 z-[100] flex items-center justify-center bg-black/80 p-4"
          onClick={closeLightbox}
          role="dialog"
          aria-modal="true"
        >
          <div
            className="relative w-full max-w-6xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="truncate text-sm text-slate-200">{lightbox.alt}</div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() =>
                    setZoom((z) => Math.max(1, +(z - 0.25).toFixed(2)))
                  }
                  className="rounded-full border border-slate-700 bg-slate-950/80 px-3 py-1 text-xs text-slate-100 hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
                  title="Zoom out"
                >
                  −
                </button>
                <button
                  type="button"
                  onClick={() =>
                    setZoom((z) => Math.min(5, +(z + 0.25).toFixed(2)))
                  }
                  className="rounded-full border border-slate-700 bg-slate-950/80 px-3 py-1 text-xs text-slate-100 hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
                  title="Zoom in"
                >
                  +
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setZoom(1);
                    setPan({ x: 0, y: 0 });
                  }}
                  className="rounded-full border border-slate-700 bg-slate-950/80 px-3 py-1 text-xs text-slate-100 hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
                  title="Reset (R)"
                >
                  Reset
                </button>
                <button
                  type="button"
                  onClick={closeLightbox}
                  className="rounded-full border border-slate-700 bg-slate-950/80 px-3 py-1 text-xs text-slate-100 hover:border-slate-500 focus:outline-none focus:ring-2 focus:ring-slate-500"
                  title="Close (Esc)"
                >
                  Close
                </button>
              </div>
            </div>

            <div
              className="flex h-[80vh] w-full items-center justify-center overflow-hidden rounded-2xl border border-slate-700 bg-slate-950"
              onMouseDown={(e) => {
                if (zoom <= 1) return;
                setIsPanning(true);
                panStartRef.current = {
                  x: e.clientX - pan.x,
                  y: e.clientY - pan.y,
                };
              }}
              onMouseMove={(e) => {
                if (!isPanning || !panStartRef.current) return;
                setPan({
                  x: e.clientX - panStartRef.current.x,
                  y: e.clientY - panStartRef.current.y,
                });
              }}
              onMouseUp={() => {
                setIsPanning(false);
                panStartRef.current = null;
              }}
              onMouseLeave={() => {
                setIsPanning(false);
                panStartRef.current = null;
              }}
              onWheel={(e) => {
                e.preventDefault();
                const delta = e.deltaY;
                setZoom((z) => {
                  const next = delta > 0 ? z - 0.15 : z + 0.15;
                  return Math.min(5, Math.max(1, +next.toFixed(2)));
                });
              }}
              style={{
                cursor: zoom > 1 ? (isPanning ? "grabbing" : "grab") : "default",
              }}
            >
              <img
                src={lightbox.src}
                alt={lightbox.alt}
                draggable={false}
                className="max-h-[80vh] w-auto max-w-full select-none"
                style={{
                  transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                }}
              />
            </div>

            <div className="mt-2 text-xs text-slate-400">
              Tip: Scroll to zoom • Drag to pan (when zoomed) • Esc to close • R to reset
            </div>
          </div>
        </div>
      ) : null}
    </main>
  );
}
