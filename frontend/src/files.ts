type Cell = string | number;

/** CSV as Hungarian Excel opens it directly: semicolons between cells and a comma in decimals. */
export function toCsv(rows: Cell[][]): string {
  const cell = (value: Cell) => {
    const text = typeof value === "number" ? String(value).replace(".", ",") : value;
    return /[";\r\n]/.test(text) ? `"${text.replaceAll('"', '""')}"` : text;
  };
  return "\uFEFF" + rows.map((row) => row.map(cell).join(";") + "\r\n").join("");
}

export function download(name: string, content: string, type: string): void {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([content], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10_000);
}
