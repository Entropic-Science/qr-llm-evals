import { Component, type ReactNode } from "react";

interface LoadBoundaryProps {
  /** What is shown in place of a part that could not be loaded or drawn. */
  fallback: ReactNode;
  /** A change of this value gives the part a fresh attempt (the address, for a page). */
  resetKey?: unknown;
  children: ReactNode;
}

/**
 * Catches a part of the app whose file could not be fetched. The pages are files of their own, fetched when first
 * opened; a tab that was opened before a deploy asks for files that are gone, and a lost connection fails the
 * same way. Without this the whole app would go blank.
 */
export class LoadBoundary extends Component<LoadBoundaryProps, { failed: boolean; failedFor: unknown }> {
  override state = { failed: false, failedFor: undefined as unknown };

  static getDerivedStateFromError(): { failed: boolean } {
    return { failed: true };
  }

  static getDerivedStateFromProps(props: LoadBoundaryProps, state: { failed: boolean; failedFor: unknown }) {
    if (!state.failed) return { failedFor: props.resetKey };
    return state.failedFor === props.resetKey ? null : { failed: false, failedFor: props.resetKey };
  }

  override render() {
    return this.state.failed ? this.props.fallback : this.props.children;
  }
}
