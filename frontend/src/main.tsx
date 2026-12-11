import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import ResearchApp from "./research/ResearchApp";
import "./styles.css";
import "./research/research.css";

const isResearch = /^\/research(?:\/|$)/.test(window.location.pathname);
createRoot(document.getElementById("root")!).render(<StrictMode>{isResearch ? <ResearchApp /> : <App />}</StrictMode>);
