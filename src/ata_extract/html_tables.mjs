// Runs Tablextract for html_tables.py. Reads the HTML on stdin, writes one JSON object on stdout. No network, no files written.
// Arguments: the folder that holds node_modules, and the one Tablextract version we accept.
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";

const NAME = "@context-dot-dev/tablextract";
const [folder, wanted] = process.argv.slice(2);
const reply = value => process.stdout.write(JSON.stringify(value));

let entry, version;
try {
  const require = createRequire(resolve(folder, "index.js"));
  version = JSON.parse(readFileSync(require.resolve(`${NAME}/package.json`), "utf8")).version;
  entry = require.resolve(NAME);
} catch (error) {
  if (error.code !== "MODULE_NOT_FOUND") throw error;
}
if (!entry) reply({ error: "not_installed" });
else if (version !== wanted) reply({ error: "wrong_version", version });
else {
  const { parseTables, extractTable } = await import(pathToFileURL(entry).href);
  const tables = parseTables(readFileSync(0, "utf8")).map(grid => {
    const rows = Array.from({ length: grid.nRows }, () => []);
    for (const cell of [...grid.cells].sort((a, b) => a.row - b.row || a.col - b.col)) if (cell.text) rows[cell.row].push(cell.text);
    return { source: rows.filter(row => row.length), table: extractTable(grid) };
  });
  reply({ version, tables });
}
