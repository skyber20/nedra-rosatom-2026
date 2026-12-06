import fs from "node:fs/promises";
import path from "node:path";

const [mode, input, output, option] = process.argv.slice(2);
const {FileBlob, SpreadsheetFile, Workbook} = mode === "single-portable" ? {} : await import("@oai/artifact-tool");

const tabs = {target: "Sheet1", pixels: "Координаты", wells: "Скважины", layers: "Интервалы", legend: "Легенда", parts: "Паспорт"};
const first = 6;
const formatMetres = "0.00";
const headers = {
  pixels: ["Скважина", "Точка", "X исходный, px", "Y исходный, px", "Глубина, м",
           "Абсолютная отметка, м", "Часть", "ID точки", "Основание", "Трасса границы",
           "Y кандидатов забоя: минимум, px", "Y кандидатов забоя: максимум, px"],
  wells: [
    "ID скважины", "Номер", "Часть", "X устья, px", "Y устья, px", "Устье, м", "Вода, м",
    "Печатная глубина, м", "Устье вдоль профиля, м", "X забоя, px", "Y забоя, px", "Метров на px по высоте",
    "Источник вертикали", "Δ к высотной линии, м", "Интервалов", "За пределом Sheet1",
    "Оруднение от, м", "Оруднение до, м", "Оруднение по подписям", "Забой", "Неразрешённые точки",
    "X уровня воды, px", "Y уровня воды, px", "Глубина воды, м", "Источник уровня воды",
  ],
  layers: [
    "ID интервала", "ID скважины", "Скважина", "Часть", "№", "Код литологии", "Описание слоя", "Статус",
    "Признак из изображения", "X верха, px", "Y верха, px", "X низа, px", "Y низа, px", "Глубина от, м",
    "Глубина до, м", "Отметка верха, м", "Отметка низа, м", "X верха вдоль профиля, м",
    "X низа вдоль профиля, м", "Основание верха", "Основание низа",
  ],
  legend: ["Код", "Название из легенды", "Отличительный знак"],
  redOre: [
    "Скважина", "Часть", "X верха, px", "Y верха, px", "X низа, px", "Y низа, px",
    "Толщина, px", "Глубина от, м", "Глубина до, м", "Красный штрих у ствола", "Опора оси", "ID скважины",
  ],
  parts: [
    "ID части", "Разрез", "Линия", "Растр", "Страница", "Часть", "X₀, px", "Y₀, px", "X₁, px", "Y₁, px",
    "X на PNG, px", "Y на PNG, px", "Метров на px по горизонтали", "Источник горизонтали",
    "Метров на px по вертикали", "Источник вертикали части", "Предупреждения",
  ],
};

function column(n) {
  return n <= 26 ? String.fromCharCode(64 + n) : column(Math.floor((n - 1) / 26)) + column((n - 1) % 26 + 1);
}

const lastCol = (key) => column(headers[key].length + 1);
const cells = (sheet, col, row) => `'${sheet}'!${col}${row}`;
const linked = (ref) => `=IF(${ref}="","",${ref})`;

function widths(sheet, list, start, row = 5) {
  list.forEach((width, i) => {
    sheet.getRange(`${column(start + i)}${row}`).format.columnWidth = width;
  });
}

function table(sheet, key, title, values, columnWidths, rowHeight = 14) {
  const end = lastCol(key);
  sheet.showGridLines = false;
  sheet.getRange("A5").format.columnWidth = 2.83203125;
  const titleRange = sheet.getRange(key === "legend" ? "B2:D2" : "B2:J2");
  titleRange.merge();
  sheet.getRange("B2").values = [[title]];
  titleRange.format.font = {name: "Helvetica Neue", size: 14, bold: true, color: "#24363c"};
  titleRange.format.rowHeight = 22;
  titleRange.format.borders = {bottom: {style: "thin", color: "#b8c6c8"}};
  const header = sheet.getRange(`B5:${end}5`);
  header.values = [headers[key]];
  header.format = {
    fill: "#e9eef0",
    font: {name: "Helvetica Neue", size: 10, bold: true, color: "#26373e"},
    verticalAlignment: "center", wrapText: true, rowHeight: 32,
  };
  widths(sheet, columnWidths, 2);
  if (values.length) {
    const body = sheet.getRange(`B6:${end}${5 + values.length}`);
    body.values = values;
    body.format.font = {name: "Helvetica Neue", size: 10, color: "#26373e"};
    body.format.verticalAlignment = "center";
    body.format.rowHeight = rowHeight;
    body.format.wrapText = true;
  }
  sheet.freezePanes.freezeRows(5);
}

function numbers(sheet, lastRow, groups, pattern = formatMetres) {
  if (lastRow < first) return;
  for (const [start, end] of groups) sheet.getRange(`${start}6:${end}${lastRow}`).setNumberFormat(pattern);
}

function wellNumber(text) {
  const n = Number(text);
  return Number.isSafeInteger(n) && String(n) === text ? n : text || null;
}

function waterSource(well) {
  if (well.water_line_candidates_px?.length > 1) return "Несколько линий";
  if (well.water_point?.calibration_warning) return "Голубая линия, конфликт масштаба";
  return {
    blue_line_intersection: "Пересечение с голубой линией",
    printed_blue_water_mark: "Подпись и синяя отметка",
    reviewed_water_depth: "Ручное наблюдение",
  }[well.water_source] ?? well.water_source ?? null;
}

function redOreMark(value) {
  return {
    mark_confirmed: "Подтверждён",
    no_corresponding_mark: "По контуру зоны",
    ambiguous_marks: "Несколько штрихов",
    outline_mark_disagree: "Расхождение с контуром",
    mark_overlaps_another_interval: "Общий штрих у интервалов",
  }[value] ?? value;
}

function scaleMethod(value) {
  return {
    scale_bar: "Линейка со шкалой",
    part_elevation_lines: "Высотные линии части",
    part_horizon_and_collars: "Высотная линия и отметки устьев своей части",
    elevation_marks: "Высотные линии",
    printed_collar_references: "Печатные высоты и линии той же части",
    printed_depths_in_part: "Согласованные глубины скважин этой части",
    pdf_size_and_printed_scale: "Размер PDF и печатный масштаб",
    image_density_and_printed_scale: "Плотность растра и печатный масштаб",
    printed_depth_and_reviewed_toe: "Печатная глубина и проверенный забой",
    printed_depth_and_detected_toe: "Печатная глубина и засечка забоя",
    conflicting_vertical_references: "Ориентиры противоречат друг другу",
    horizons_disagree_with_printed_depth: "Высотные линии, глубина по OCR расходится",
  }[value] ?? value ?? "Нет калибровки";
}

function officialHeaders(layerLimit) {
  const targetHeaders = ["Номер скважины", "Абсолютная отметка устья", "Абсолютная отметка уровня подземных вод"];
  for (let i = 1; i <= layerLimit; i++) {
    targetHeaders.push(`Абсолютная отметка подошвы слоя ${i}`, `Описание слоя ${i}`);
  }
  targetHeaders.push("Урановые оруднения с бортовым содержанием 0.01% и более", null);
  return targetHeaders;
}

async function create(input, out, preview) {
  const {request, labels} = JSON.parse(await fs.readFile(input, "utf8"));
  // Preserve all layers: the original template provides 18 slots, additional pairs extend it.
  const layerLimit = Math.max(18, ...request.wells.map(w => w.intervals.length));
  const lookup = new Map(labels.labels.map((x) => [x.interval_id, x]));
  const wb = Workbook.create();
  const sheets = Object.fromEntries(Object.entries(tabs).map(([id, name]) => [id, wb.worksheets.add(name)]));
  const layers = [];
  const pixels = [];
  const wellRows = request.wells.map((w) => {
    const number = wellNumber(w.number);
    const pointRow = (point, name, id, method) => [
      number, name, ...point.source_px, point.depth_m, point.elevation_m, w.part_id, id, method,
      point.unet_track ?? null, ...(point.position_range_y_px ?? [null, null]),
    ];
    pixels.push(pointRow(w.collar, "Устье", w.id, "Ось скважины на поверхности"));
    if (w.water_point) {
      pixels.push(pointRow(w.water_point, "Уровень воды", `${w.id}:water`, waterSource(w)));
    }
    for (const i of w.intervals) {
      const label = lookup.get(i.id);
      const isToe = i.bottom.status.endsWith("_toe");
      pixels.push(pointRow(i.bottom, isToe ? "Забой" : `Подошва слоя ${i.order}`, i.id,
        isToe ? "Конечная засечка ствола" : label.geometry_review ? "Граница не разрешена алгоритмом" : "Пересечение трассы с осью"));
      layers.push([
        i.id, w.id, wellNumber(w.number), i.part_id, i.order, label.code, null,
        label.geometry_review ? "Граница не разрешена" : label.code ? "Классификация VLM" : "Не определено",
        label.evidence,
        ...i.top.source_px, ...i.bottom.source_px,
        i.top.depth_m, i.bottom.depth_m, i.top.elevation_m, i.bottom.elevation_m,
        i.top.along_m, i.bottom.along_m, i.top.status, i.bottom.status,
      ]);
    }
    const detected = w.red_ore_intervals ?? [];
    const only = detected.length === 1 ? detected[0] : null;
    const ore = w.ore.length === 1 ? w.ore[0] : w.ore.length ? null :
      only?.axis_supported && ["mark_confirmed", "no_corresponding_mark"].includes(only.mark_evidence) ? only : null;
    return [
      w.id, wellNumber(w.number), w.part_id, ...w.collar.source_px, w.collar.elevation_m, w.water_m,
      w.printed_depth_m, w.collar.along_m, w.toe?.source_px[0] ?? null, w.toe?.source_px[1] ?? null,
      w.vertical_metres_per_pixel, scaleMethod(w.vertical_source), w.collar_check?.minus_printed_m ?? null,
      w.intervals.length, Math.max(0, w.intervals.length - layerLimit), ore?.from_m ?? null, ore?.to_m ?? null,
      w.ore.map((x) => `${x.from_m}–${x.to_m} м · ${x.grade_pct}%`).join("\n"),
      w.toe?.detection_method === "native_terminal_cap" ? "Конечная засечка ствола" : w.toe?.status === "detected_toe" ? "Засечка и подпись" : w.toe ? "Проверен на скане" : "Положение неизвестно",
      w.excluded_contacts.length + w.trace_review_count,
      w.water_point?.source_px[0] ?? null, w.water_point?.source_px[1] ?? null,
      w.water_depth_m ?? null, waterSource(w),
    ];
  });
  const lithology = labels.legend.map((l) => [l.code, l.name, l.pattern]);
  const redOreSheet = request.red_ore_legend ? wb.worksheets.add("Красные зоны") : null;
  const redOreRows = request.wells.flatMap((w) => (w.red_ore_intervals ?? []).map((i) => [
    wellNumber(w.number), w.part_id, ...i.source_top_px, ...i.source_bottom_px, i.vertical_thickness_px,
    i.from_m, i.to_m, redOreMark(i.mark_evidence), i.axis_supported ? "По видимому стволу" : "По проекции оси", w.id,
  ]));
  if (redOreSheet) {
    table(redOreSheet, "redOre", "Красные зоны уранового оруденения", redOreRows,
      [15, 23, 14, 14, 14, 14, 15, 15, 15, 33, 25, 30], 23);
    redOreSheet.getRange("B3:L3").merge();
    redOreSheet.getRange("B3").values = [["Красный класс легенды от 0,01 %. Координаты в исходном растре, нижняя граница исключена."]];
    redOreSheet.getRange("B3:L3").format.font = {name: "Helvetica Neue", size: 10, color: "#52646b"};
    numbers(redOreSheet, 5 + redOreRows.length, [["D", "H"]], "0");
    numbers(redOreSheet, 5 + redOreRows.length, [["I", "J"]]);
  }
  const parts = request.parts.map((s) => [
    s.id, s.section_id, s.line, s.source_id, s.page, s.part, ...s.source_bbox_px, ...s.image_origin_px,
    s.scale.horizontal, scaleMethod(s.scale.horizontal_source),
    s.scale.vertical, scaleMethod(s.scale.vertical_source), s.scale.warnings.join(", "),
  ]);
  table(sheets.pixels, "pixels", "Точки на исходном растре", pixels,
    [14, 23, 17, 17, 14, 22, 23, 34, 35, 13, 26, 26], 25);
  table(sheets.wells, "wells", "Скважины и калибровка", wellRows,
    [29, 12, 23, 12, 12, 13, 13, 15, 19, 12, 12, 16, 32, 16, 13, 14, 14, 14, 32, 22, 14, 15, 15, 16, 32], 31);
  table(sheets.layers, "layers", "Интервалы по стволам", layers,
    [34, 28, 13, 22, 7, 14, 40, 19, 48, 13, 13, 13, 13, 14, 14, 15, 15, 17, 17, 19, 19], 31);
  table(sheets.legend, "legend", "Литология по печатной легенде", lithology, [12, 67, 72], 30);
  table(sheets.parts, "parts", "Паспорт исходных растров", parts,
    [23, 16, 19, 14, 12, 12, 12, 12, 12, 12, 12, 12, 19, 33, 19, 35, 31], 32);
  const info = [
    [sheets.pixels, "Начало координат в левом верхнем углу исходного растра. X направлен вправо, Y вниз.", "J"],
    [sheets.legend, `${request.legend.file}, лист ${request.legend.page} · ${labels.producer}`, "D"],
    [sheets.parts, `${request.source.filename}, лист ${request.source.page}, SHA-256 ${request.source.sha256}\nМетод: ${request.contact_method ?? "unet"}. Веса: ${request.checkpoint_sha256 ?? "не используются"}`, "J"],
    [sheets.layers, "Описание обновляется по коду из листа «Легенда». Координаты и отметки относятся к своей части.", "J"],
  ];
  for (const [sheet, summary, end] of info) {
    sheet.getRange(`B3:${end}3`).merge();
    sheet.getRange("B3").values = [[summary]];
    sheet.getRange(`B3:${end}3`).format.font = {name: "Helvetica Neue", size: 10, color: "#52646b"};
  }
  sheets.parts.getRange("B3:J3").format.wrapText = true;
  sheets.parts.getRange("B3:J3").format.rowHeight = 30;
  numbers(sheets.wells, 5 + wellRows.length, [["E", "J"], ["K", "L"], ["N", "N"], ["R", "S"], ["W", "Y"]]);
  numbers(sheets.wells, 5 + wellRows.length, [["M", "M"]], "0.000000");
  numbers(sheets.pixels, 5 + pixels.length, [["D", "G"]]);
  numbers(sheets.layers, 5 + layers.length, [["K", "T"]]);
  numbers(sheets.parts, 5 + parts.length, [["N", "N"], ["P", "P"]], "0.000000");

  if (layers.length) {
    const descriptions = layers.map((_, i) => {
      const ref = `G${first + i}`;
      const legend = `'${tabs.legend}'!$B$6:$D$${Math.max(6, 5 + lithology.length)}`;
      return [`=IF(${ref}="","Не определено",IFERROR(VLOOKUP(${ref},${legend},2,FALSE),"Код вне легенды"))`];
    });
    sheets.layers.getRange(`H6:H${5 + layers.length}`).formulas = descriptions;
  }

  const targetHeaders = officialHeaders(layerLimit);
  const targetEnd = column(targetHeaders.length);
  const target = sheets.target;
  target.showGridLines = false;
  target.getRange(`A1:${targetEnd}1`).values = [targetHeaders];
  target.getRange(`A1:${targetEnd}1`).format = {
    fill: "#e9eef0", font: {name: "Helvetica Neue", size: 10, bold: true, color: "#26373e"},
    wrapText: true, verticalAlignment: "center", rowHeight: 46,
  };
  widths(target, [17, 22, 27, ...Array.from({length: layerLimit}, () => [25, 38]).flat(), 34, 16], 1, 1);
  let layerRow = first;
  const targetFormulas = request.wells.map((w, i) => {
    const wellRow = first + i;
    const row = ["C", "G", "H"].map((name) => linked(cells(tabs.wells, name, wellRow)));
    for (let j = 0; j < layerLimit; j++) {
      const interval = w.intervals[j];
      row.push(interval && !interval.bottom.status.endsWith("_toe")
        ? linked(cells(tabs.layers, "R", layerRow + j)) : null,
        interval ? linked(cells(tabs.layers, "H", layerRow + j)) : null);
    }
    layerRow += w.intervals.length;
    return [...row, ...["R", "S"].map((name) => linked(cells(tabs.wells, name, wellRow)))];
  });
  if (targetFormulas.length) {
    const targetLast = targetFormulas.length + 1;
    const range = target.getRange(`A2:${targetEnd}${targetLast}`);
    range.formulas = targetFormulas;
    range.format.font = {name: "Helvetica Neue", size: 10, color: "#26373e"};
    range.format.rowHeight = 34;
    range.format.verticalAlignment = "center";
    range.format.wrapText = true;
    for (const c of ["B", "C", ...Array.from({length: layerLimit}, (_, i) => column(4 + 2 * i)), column(4+layerLimit*2), targetEnd]) {
      target.getRange(`${c}2:${c}${targetLast}`).setNumberFormat(formatMetres);
    }
  }
  target.freezePanes.freezeRows(1);

  wb.recalculate();
  if (preview) {
    const previews = {
      [tabs.target]: `A1:H${Math.min(9, 1 + wellRows.length)}`,
      [tabs.pixels]: `A1:K${Math.min(16, 5 + pixels.length)}`,
      [tabs.wells]: `A1:J${Math.min(14, 5 + wellRows.length)}`,
      [tabs.layers]: `A1:J${Math.min(14, 5 + layers.length)}`,
      [tabs.legend]: `A1:D${Math.min(17, 5 + lithology.length)}`,
      [tabs.parts]: `A1:J${Math.min(12, 5 + parts.length)}`,
    };
    if (redOreSheet) previews[redOreSheet.name] = `A1:L${Math.min(14, 5 + redOreRows.length)}`;
    for (const [name, range] of Object.entries(previews)) {
      const png = await wb.render({sheetName: name, range, scale: 1.2});
      await fs.writeFile(path.join(out, `preview-${name}.png`), new Uint8Array(await png.arrayBuffer()));
    }
  }
  const errors = await wb.inspect({kind:"match",searchTerm:"#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!|#SPILL!|#CALC!",options:{useRegex:true,maxResults:10}});
  await fs.writeFile(path.join(out,"formula-check.json"), errors.ndjson);
  const output = await SpreadsheetFile.exportXlsx(wb);
  const file = path.join(out, "Разрез.xlsx");
  await output.save(file);
  await fs.rm(`${file}.inspect.ndjson`, {force: true});
}

function savedRows(wb, key) {
  const sheet = wb.worksheets.getItem(tabs[key]);
  const used = sheet.getUsedRange();
  const last = used.rowIndex + used.rowCount;
  if (last < first) return [];
  return sheet.getRange(`B6:${lastCol(key)}${last}`).values
    .map((data, index) => ({data, row: index + first})).filter(({data}) => data[0] != null && data[0] !== "");
}

function indexed(records, key) {
  const result = new Map();
  for (const item of records) {
    if (result.has(item.id)) throw new Error(`Повторный ID в листе «${tabs[key]}»: ${item.id}`);
    result.set(item.id, item);
  }
  return result;
}

const numeric = (value) => typeof value === "number" && Number.isFinite(value);

async function scene(workbook, output) {
  const wb = await SpreadsheetFile.importXlsx(await FileBlob.load(workbook));
  const legend = indexed(savedRows(wb, "legend").map(({data: [id, name]}) => ({id, name})), "legend");
  const parts = indexed(savedRows(wb, "parts").map(({data: [id, section, line, raster, page, part, x0, y0, , , , , horizontal]}) => ({
    id, section, line, raster, page, part, x0, y0, horizontal, wells: [],
  })), "parts");
  const wells = indexed(savedRows(wb, "wells").map(({data}) => {
    const [id, number, part, x, y, z, water, depth, along] = data;
    return {id, number, part, x, y, z, water, depth, along, water_x: data[21] ?? null,
            water_y: data[22] ?? null, intervals: []};
  }), "wells");
  for (const well of wells.values()) {
    if (!parts.has(well.part) || ![well.x, well.y].every(numeric)) {
      throw new Error(`Неверная привязка или координаты скважины ${well.id}`);
    }
    parts.get(well.part).wells.push(well);
  }
  if (wb.worksheets.items.some(s => s.name === "Красные зоны")) {
    const sheet = wb.worksheets.getItem("Красные зоны");
    const used = sheet.getUsedRange();
    const last = used.rowIndex + used.rowCount;
    if (last >= 6) for (const row of sheet.getRange(`B6:M${last}`).values) {
      const well = wells.get(row[11]);
      if (!well) continue;
      (well.ore ??= []).push({x1:row[2],y1:row[3],x2:row[4],y2:row[5],d1:row[7],d2:row[8],evidence:row[9],axis:row[10]});
    }
  }
  const intervals = indexed(savedRows(wb, "layers").map(({data, row}) => {
    const [id, well, , part, order, code, , status, evidence, x1, y1, x2, y2, d1, d2, z1, z2, s1, s2] = data;
    if (code && !legend.has(code)) throw new Error(`Код ${code} интервала ${id} отсутствует на листе «Легенда»`);
    return {id, well, part, order, code, name: legend.get(code)?.name ?? "Не определено", status, evidence,
            x1, y1, x2, y2, d1, d2, z1, z2, s1, s2, row};
  }), "layers");
  for (const i of intervals.values()) {
    const well = wells.get(i.well);
    if (!well || well.part !== i.part || ![i.x1, i.y1, i.x2, i.y2].every(numeric) || i.y2 <= i.y1) {
      throw new Error(`Неверная привязка или координаты интервала ${i.id}`);
    }
    well.intervals.push(i);
  }
  for (const well of wells.values()) {
    well.intervals.sort((a, b) => a.order - b.order);
    for (let index = 0; index < well.intervals.length; index++) {
      const item = well.intervals[index];
      const prev = well.intervals[index - 1];
      if (item.order !== index + 1 || (prev && Math.abs(prev.y2 - item.y1) > 1e-6)) {
        throw new Error(`Нарушен порядок интервалов скважины ${well.id}`);
      }
    }
  }
  for (const part of parts.values()) {
    part.metres = part.wells.length > 0 && part.wells.every((w) => (
      [w.along, w.z].every(numeric) && w.intervals.every((i) => [i.s1, i.s2, i.z1, i.z2].every(numeric))
    ));
  }
  await fs.writeFile(output, JSON.stringify({parts: [...parts.values()], legend: [...legend.values()]}));
}

async function writePortableSheet(output, head, rows, columnWidths) {
  const {default: ExcelJS} = await import('exceljs');
  const book = new ExcelJS.Workbook();
  const sheet = book.addWorksheet('Sheet1', {views: [{state: 'frozen', ySplit: 1, showGridLines: false}]});
  sheet.columns = columnWidths.map(width => ({width}));
  sheet.addRow(head);
  sheet.addRows(rows);
  sheet.eachRow((row, number) => {
    const header = number === 1;
    row.height = header ? 56 : 54;
    row.eachCell({includeEmpty: header}, (cell, col) => {
      cell.font = {name: 'Helvetica Neue', size: 10, bold: header, color: {argb: header ? 'FFFFFFFF' : 'FF26373E'}};
      cell.alignment = {wrapText: true, vertical: 'middle'};
      if (header) cell.fill = {type: 'pattern', pattern: 'solid', fgColor: {argb: 'FF244B58'}};
      else if (col === 2 || col === 3 || head[col - 1]?.startsWith('Абсолютная отметка подошвы слоя')) cell.numFmt = '0.00';
      else if (head[col - 1] === 'Вертикальный масштаб, м/px') cell.numFmt = '0.00000';
      else if (head[col - 1]?.endsWith(', с')) cell.numFmt = '0.000';
    });
  });
  await book.xlsx.writeFile(output);
}

async function single(input, output, preview) {
  const {request, labels, photo, seconds, ore_seconds, reader} = JSON.parse(await fs.readFile(input, 'utf8'));
  const byInterval = new Map(labels.labels.map(item => [item.interval_id, item]));
  const parts = new Map(request.parts.map(item => [item.id, item]));
  const layerLimit = 18;
  const head = officialHeaders(layerLimit);
  const meta = ['ID фото','Исходный PDF','Страница','Объект PDF','Разрез','Часть','Линия','Найдено интервалов','Типов определено','Проверить границы','Вертикальный масштаб, м/px','Источник масштаба','Извлечение растра и проверка, с','OCR, с','Геометрия, разделение и калибровка без OCR, с','U-Net и трассировка, с','Подготовка фрагментов, с','Подготовка просмотра, с','Чтение Codex, с','Проверка ответов, с','Запись Excel, с','Сумма этапов, с','От старта до готового Excel с ожиданием, с','Чтение оруднения, с','Все интервалы оруднения, глубины от–до, м'];
  if (!photo.object) meta[1] = 'Исходный файл';
  if (photo.detector === 'nvidia' || photo.detector === 'cv')
    meta[meta.indexOf('U-Net и трассировка, с')] = photo.detector === 'nvidia' ? 'SegFormer-B2 и трассировка, с' : 'Поиск границ OpenCV, с';
  if (reader) meta[meta.indexOf('Чтение Codex, с')] = `Чтение ${reader}, с`;
  head.push(...meta);
  const overflow = Math.max(layerLimit,...request.wells.map(w => w.intervals.length));
  for(let i=layerLimit+1;i<=overflow;i++) head.push(`Абсолютная отметка подошвы слоя ${i}`,`Описание слоя ${i}`);
  const maxOre = Math.max(1, ...request.wells.map(w => w.ore.length));
  const oreHead = [];
  for (let i=1; i<=maxOre; i++) oreHead.push(`Оруднение ${i}, от, м`, `Оруднение ${i}, до, м`,
    `Оруднение ${i}, диапазон содержания`, `Оруднение ${i}, содержание, %`);
  head.push(...oreHead, 'Проверка скважины', 'ID скважины на чертеже', 'Источник растра');
  const unresolved = (request.unresolved_wells ?? []).map(w => ({number:String(w.well_id ?? ''),
    id:`${w.section_id}:w${w.well_index}`, section_id:w.section_id, unresolved:true, intervals:[], ore:[]}));
  const wells = [...request.wells, ...unresolved];
  const rows=[];
  for(const w of wells.length ? wells : [null]) {
    const layers=w?.intervals ?? [];
    const pairs = layers.map(i => [i.bottom.elevation_m,byInterval.get(i.id)?.name ?? null]);
    const row=[w ? wellNumber(w.number) : null, w?.collar?.elevation_m ?? null,w?.water_m ?? null];
    for(let i=0;i<layerLimit;i++) row.push(...(pairs[i] ?? [null,null]));
    const ore=(w?.ore ?? []).filter(hit => (hit.grade_pct ?? hit.grade_min_pct ?? 0) >= .01)
      .sort((a,b) => a.from_m-b.from_m)[0];
    const part=parts.get(w?.part_id);
    row.push(ore?.from_m ?? null,ore?.to_m ?? null,photo.id,photo.file,photo.page,photo.object,part?.section_id ?? null,part?.part ?? null,part?.line ?? null,layers.length,pairs.filter(p => p[1]).length,layers.filter(i=>byInterval.get(i.id)?.geometry_review).length,w?.vertical_metres_per_pixel ?? null,scaleMethod(w?.vertical_source),...seconds, ore_seconds, w?.ore?.map(hit=>`${hit.from_m.toFixed(2)}–${hit.to_m.toFixed(2)}`).join(' | ') || null);
    for(let i=layerLimit;i<overflow;i++) row.push(...(pairs[i] ?? [null,null]));
    for(let i=0;i<maxOre;i++) {
      const hit = w?.ore[i];
      row.push(hit?.from_m ?? null, hit?.to_m ?? null, hit ?
        ((hit.grade_pct ?? hit.grade_min_pct ?? 0) >= .01 ? '≥ 0,01%' : '< 0,01%') : null, hit?.grade_pct ?? null);
    }
    const notes = [];
    if (!w) notes.push('Скважины не обнаружены');
    if (w?.unresolved) notes.push('Устье обнаружено, панель не установлена');
    if (w && !w.number) notes.push('Номер требует проверки');
    if (w && !w.toe && !w.unresolved) notes.push('Забой не подтверждён');
    if (w && !w.vertical_metres_per_pixel) notes.push('Нет подтверждённого масштаба');
    if (w?.vertical_source === 'horizons_disagree_with_printed_depth') notes.push('Проверить глубину по OCR');
    const missing = layers.filter(i => !byInterval.get(i.id)?.code).length;
    if (missing) notes.push(`Не определена порода в ${missing} интервалах`);
    const degraded = layers.filter(i => byInterval.get(i.id)?.provider_error).length;
    if (degraded) notes.push(`Запасной режим после ошибки API в ${degraded} интервалах`);
    row.push(notes.join('. ') || null, w?.id ?? null, part?.source_id ?? w?.section_id ?? null);
    rows.push(row);
  }
  const columnWidths = [17,20,24,...Array.from({length:layerLimit},()=>[18,41]).flat(),29,14,...meta.map((_,i)=>i===1?29:i===11?32:19),...Array.from({length:overflow-layerLimit},()=>[18,41]).flat(),...oreHead.map(()=>19),46,28,21];
  if (mode === "single-portable") return writePortableSheet(output, head, rows, columnWidths);
  const wb = Workbook.create();
  const sheet = wb.worksheets.add('Sheet1');
  sheet.showGridLines=false;
  const last=column(head.length);
  sheet.getRange(`A1:${last}1`).values=[head];
  sheet.getRange(`A2:${last}${rows.length+1}`).values=rows;
  const all=sheet.getRange(`A1:${last}${rows.length+1}`);
  all.format.font={name:'Helvetica Neue',size:10,color:'#26373e'};
  all.format.wrapText=true;all.format.verticalAlignment='center';all.format.rowHeight=54;
  sheet.getRange(`A1:${last}1`).format={fill:'#244b58',font:{name:'Helvetica Neue',bold:true,color:'#ffffff',size:10},wrapText:true,verticalAlignment:'center',rowHeight:56};
  widths(sheet,columnWidths,1,1);
  for(let i=0;i<layerLimit;i++){const col=column(4+2*i);sheet.getRange(`${col}2:${col}${rows.length+1}`).setNumberFormat('0.00');}
  sheet.getRange(`B2:C${rows.length+1}`).setNumberFormat('0.00');
  sheet.getRange(`AZ2:AZ${rows.length+1}`).setNumberFormat('0.00000');
  sheet.getRange(`BA2:BM${rows.length+1}`).setNumberFormat('0.000');
  sheet.freezePanes.freezeRows(1);
  const file=await SpreadsheetFile.exportXlsx(wb);await file.save(output);
  if(preview) {const blob=await wb.render({sheetName:'Sheet1',range:`A1:G${Math.min(7,rows.length+1)}`,scale:1});await fs.writeFile(preview,new Uint8Array(await blob.arrayBuffer()));}
}

if (mode === "export") await create(input, output, option === "preview");
else if (mode === "single" || mode === "single-portable") await single(input, output, option);
else if (mode === "scene") await scene(input, output);
else throw new Error("Укажите export или scene");
