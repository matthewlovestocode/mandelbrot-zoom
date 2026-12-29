import type { NextConfig } from "next";

// Everything renders on the visitor's GPU, so the site is exported as plain files.
const config: NextConfig = { output: "export" };

export default config;
