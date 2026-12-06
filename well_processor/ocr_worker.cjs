// One local OCR worker per language, reused across all regions in an upload.
const fs = require('node:fs');
const path = require('node:path');
const readline = require('node:readline');
const { createWorker } = require('tesseract.js');

async function main() {
  const langPath = process.argv[2];
  for (const lang of ['rus', 'eng']) {
    const model = path.join(path.dirname(require.resolve('@tesseract.js-data/' + lang + '/package.json')),
      '4.0.0_best_int', lang + '.traineddata.gz');
    fs.copyFileSync(model, path.join(langPath, lang + '.traineddata.gz'));
  }
  const workers = new Map();
  const commands = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
  try {
    for await (const line of commands) {
      const { file, lang, psm, whitelist = '' } = JSON.parse(line);
      if (!workers.has(lang)) {
        workers.set(lang, await createWorker(lang, 1, { langPath, cacheMethod: 'none' }));
      }
      const worker = workers.get(lang);
      await worker.setParameters({ tessedit_pageseg_mode: String(psm), user_defined_dpi: '300', tessedit_char_whitelist: whitelist });
      const { data } = await worker.recognize(file, {}, { text: true, tsv: true });
      process.stdout.write(JSON.stringify({ text: data.text, tsv: data.tsv }) + '\n');
    }
  } finally {
    await Promise.all([...workers.values()].map(worker => worker.terminate()));
  }
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
