export function dateLabel(timestamp: number): string {
  const date = new Date(timestamp);
  const today = new Date();
  const startOfToday = new Date(today.getFullYear(), today.getMonth(), today.getDate()).getTime();
  const day = 86_400_000;

  if (timestamp >= startOfToday) return 'Today';
  if (timestamp >= startOfToday - day) return 'Yesterday';
  return date.toLocaleDateString('en-US', { day: 'numeric', month: 'short' });
}

export function padDex(dex: number): string {
  return String(dex).padStart(3, '0');
}

export function percent(score: number): number {
  return Math.max(0, Math.min(100, Math.round(score * 100)));
}
