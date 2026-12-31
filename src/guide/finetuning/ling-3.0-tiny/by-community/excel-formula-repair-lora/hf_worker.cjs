"use strict";
const denyNetwork = () => { throw new Error("Network disabled in formula worker"); };
require("node:net").Socket.prototype.connect = denyNetwork;
require("node:net").Server.prototype.listen = denyNetwork;
require("node:dgram").createSocket = denyNetwork;
globalThis.fetch = denyNetwork;
const { HyperFormula } = require("hyperformula");
const excel = new Set(require("./excel_functions.json"));
const extensions = new Set(["SUMMARIZE", "SUMX", "DCOUNTX", "COUNTX", "AVERAGEX", "MINX", "MAXX", "MEDIANX"]);
const config = {
  licenseKey: "gpl-v3", useArrayArithmetic: true, evaluateNullToZero: true,
  leapYear1900: true, nullDate: {year: 1899, month: 12, day: 31},
  maxRows: 10000, maxColumns: 512, useWildcards: true, useRegularExpressions: false
};

function evaluate(req) {
  const hf = HyperFormula.buildEmpty(config);
  try {
    hf.addNamedExpression("TRUE", "=TRUE()");
    hf.addNamedExpression("FALSE", "=FALSE()");
    for (const name of Object.keys(req.table)) hf.addSheet(name);
    const missing = req.calls.filter(f => !hf.getFunctionPlugin(f) && (excel.has(f) || extensions.has(f)));
    const otherDialect = req.calls.filter(f => hf.getFunctionPlugin(f) && !excel.has(f));
    const incompatible = missing.concat(otherDialect);
    if (incompatible.length) return {status: "unsupported", unsupported: incompatible,
      detail: "Function outside the shared Excel worksheet / engine dialect"};
    hf.batch(() => {
      for (const [name, cells] of Object.entries(req.table)) {
        const id = hf.getSheetId(name);
        for (const [a1, [kind, value]] of Object.entries(cells)) {
          const addr = hf.simpleCellAddressFromString(a1, id);
          hf.setCellContents(addr, [[kind === "s" ? "'" + value : value]]);
        }
      }
    });
    const a = {sheet: hf.getSheetId(req.sheet), row: req.row, col: req.col};
    const begin = performance.now();
    hf.setCellContents(a, [[req.formula]]);
    const value = hf.getCellValue(a);
    const candCalls = Array.isArray(req.candidate_calls) ? req.candidate_calls : req.calls;
    const errorResult = (v) => {
      if (candCalls.includes("FILTER") && v.value === "#N/A" && v.message === "Empty range not allowed.")
        return {status: "unsupported", error_type: v.value, detail: "Empty FILTER: Excel emits #CALC!, engine emits #N/A"};
      const status = v.type === "PARSING" || v.type === "ERROR" ? "parse_error" :
        ["CYCLE", "LIC"].includes(v.type) ? "engine_error" : "excel_error";
      return {status, error_type: v.value, detail: v.message || ""};
    };
    let result;
    if (value && typeof value === "object") {
      result = errorResult(value);
    } else if (hf.getCellType(a) === "ARRAYFORMULA") {
      if (candCalls.some(f => ["ROW", "COLUMN", "OFFSET", "CELL", "SHEET", "SHEETS"].includes(f))) {
        return {status: "unsupported", detail: "Location-dependent spill shape"};
      }
      const actual = hf.calculateFormula(req.formula, a.sheet);
      if (!Array.isArray(actual) && Object.is(actual, value))
        return {status: "ok", value, engine_ms: +(performance.now() - begin).toFixed(3)};
      if (!Array.isArray(actual) || !actual.length || !actual[0].length)
        return {status: "unsupported", detail: "Array shape unavailable"};
      if (actual.length * actual[0].length > 100000)
        return {status: "resource_limit", detail: "Spill exceeds output limit"};
      const end = {sheet: a.sheet, row: a.row + actual.length - 1, col: a.col + actual[0].length - 1};
      const written = hf.getRangeValues({start: a, end});
      const err = written.flat().find(v => v && typeof v === "object");
      if (err) result = errorResult(err);
      else if (JSON.stringify(written) !== JSON.stringify(actual))
        result = {status: "unsupported", detail: "Spill shape/value verification failed"};
      else result = {status: "ok", value: written.length === 1 && written[0].length === 1 ? written[0][0] : written};
    } else {
      result = {status: "ok", value};
    }
    result.engine_ms = +(performance.now() - begin).toFixed(3);
    return result;
  } finally {
    hf.destroy();
  }
}

const readline = require("node:readline");
const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on("line", (line) => {
  if (!line.trim()) return;
  let out;
  try {
    out = evaluate(JSON.parse(line));
  } catch (e) {
    out = { status: "engine_error", detail: String(e.message || e) };
  }
  process.stdout.write(JSON.stringify(out) + "\n");
});
