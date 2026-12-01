/** @type {import('next').NextConfig} */
const repo = "ada-2025-project-merlot";
const isGithubActions = process.env.GITHUB_ACTIONS === "true";

const nextConfig = {
  // Static export -> outputs /out
  output: "export",

  // GitHub Pages project site: https://<org>.github.io/<repo>/
  basePath: isGithubActions ? `/${repo}` : "",
  assetPrefix: isGithubActions ? `/${repo}/` : "",

  // Strongly recommended for static hosting on Pages
  trailingSlash: true,

  // If you ever use next/image, Pages needs this
  images: { unoptimized: true },
};

module.exports = nextConfig;
