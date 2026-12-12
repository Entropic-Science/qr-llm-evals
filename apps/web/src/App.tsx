import { lazy, Suspense, type ComponentType } from "react";
import { Route, Switch, useLocation } from "wouter";

import { Layout } from "./components/Layout";
import { LoadBoundary } from "./components/LoadBoundary";
import { Configure } from "./routes/configure";

// The setup is the first page and is part of the first file. Every other page is a file of its own, fetched when
// it is first opened, so a visitor who sets up a study does not download the results views and the documents.
// eslint-disable-next-line @typescript-eslint/no-explicit-any -- a page takes the props its own route gives it
function page<Name extends string>(load: () => Promise<Record<Name, ComponentType<any>>>, name: Name) {
  return lazy(async () => ({ default: (await load())[name] }));
}

const Account = page(() => import("./routes/Account"), "Account");
const Admin = page(() => import("./routes/Admin"), "Admin");
const Login = page(() => import("./routes/Auth"), "Login");
const Signup = page(() => import("./routes/Auth"), "Signup");
const Docs = page(() => import("./routes/Docs"), "Docs");
const Evals = page(() => import("./routes/Evals"), "Evals");
const EvalsAdd = page(() => import("./routes/EvalsAdd"), "EvalsAdd");
const Join = page(() => import("./routes/Join"), "Join");
const Live = page(() => import("./routes/Live"), "Live");
const NotFound = page(() => import("./routes/NotFound"), "NotFound");
const Prereg = page(() => import("./routes/Prereg"), "Prereg");
const Run = page(() => import("./routes/Run"), "Run");
const Study = page(() => import("./routes/studies/Study"), "Study");
const StudyData = page(() => import("./routes/studies/StudyData"), "StudyData");
const StudyPrereg = page(() => import("./routes/studies/StudyPrereg"), "StudyPrereg");

function PageLoading() {
  return <section className="run-loading page-loading" role="status"><span aria-hidden="true" /><p>Loading…</p></section>;
}

/** Shown when the file of a page could not be fetched. A reload gets the build that is deployed now. */
function PageUnavailable() {
  return <section className="empty-state" role="alert"><p className="eyebrow">Page not loaded</p><h1>This page could not be loaded.</h1><p>Either the connection was lost, or the site was updated after this tab was opened. Reload to try again.</p><button className="button button--primary" type="button" onClick={() => window.location.reload()}>Reload</button></section>;
}

export function App() {
  const [location] = useLocation();
  return <Layout><LoadBoundary resetKey={location} fallback={<PageUnavailable />}><Suspense fallback={<PageLoading />}><Switch><Route path="/" component={Configure} /><Route path="/login" component={Login} /><Route path="/signup" component={Signup} /><Route path="/account" component={Account} /><Route path="/admin" component={Admin} /><Route path="/prereg" component={Prereg} /><Route path="/runs/:runId/live" component={Live} /><Route path="/runs/:runId" component={Run} /><Route path="/s/:joinCode" component={Join} /><Route path="/studies/:studyId/prereg" component={StudyPrereg} /><Route path="/studies/:studyId/data" component={StudyData} /><Route path="/studies/:studyId" component={Study} /><Route path="/evals/add" component={EvalsAdd} /><Route path="/evals" component={Evals} /><Route path="/docs/:rest*" component={Docs} /><Route path="/docs" component={Docs} /><Route component={NotFound} /></Switch></Suspense></LoadBoundary></Layout>;
}
