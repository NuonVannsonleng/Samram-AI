import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../services/api";
import type { ClassesResponse, WasteClass } from "../types/api";

export interface AsyncState<T> {
  data: T | undefined;
  error: string | undefined;
  loading: boolean;
  reload: () => void;
}

/** Run an async loader on mount and whenever deps change; exposes loading / error / data. */
export function useAsync<T>(loader: () => Promise<T>, deps: unknown[] = []): AsyncState<T> {
  const [data, setData] = useState<T>();
  const [error, setError] = useState<string>();
  const [loading, setLoading] = useState(true);
  const [tick, setTick] = useState(0);
  const reload = useCallback(() => setTick((t) => t + 1), []);

  useEffect(() => {
    let alive = true;
    setLoading(true);
    setError(undefined);
    loader()
      .then((d) => alive && setData(d))
      .catch((e: Error) => alive && setError(e.message))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);

  return { data, error, loading, reload };
}

/** Call fn every `ms` while `active` is true. */
export function useInterval(fn: () => void, ms: number, active: boolean): void {
  const saved = useRef(fn);
  saved.current = fn;
  useEffect(() => {
    if (!active) return;
    const id = window.setInterval(() => saved.current(), ms);
    return () => window.clearInterval(id);
  }, [ms, active]);
}

let classesPromise: Promise<ClassesResponse> | undefined;

/** Class names, colours and recycling advice (fetched once per page load). */
export function useClasses(): { byKey: Record<string, WasteClass>; list: WasteClass[]; disclaimer: string } {
  const [res, setRes] = useState<ClassesResponse>();
  useEffect(() => {
    classesPromise ??= api.classes().catch((e) => {
      classesPromise = undefined;
      throw e;
    });
    classesPromise.then(setRes).catch(() => undefined);
  }, []);
  const list = res?.classes ?? [];
  return { list, byKey: Object.fromEntries(list.map((c) => [c.key, c])), disclaimer: res?.disclaimer ?? "" };
}
