const motorNames = [
  "FL 髋", "FL 大腿", "FL 小腿", "FR 髋", "FR 大腿", "FR 小腿",
  "RR 髋", "RR 大腿", "RR 小腿", "RL 髋", "RL 大腿", "RL 小腿",
];
const xmlAnglesRad = Array(12).fill(null);
const directions = Array(12).fill(null);
const rows = [];
let unit = "rad";
let latest = Array(12).fill(null);

const motors = document.querySelector("#motors");
const notice = document.querySelector("#notice");
const connection = document.querySelector("#connection");

function number(value, digits = 4) {
  if (value === null || value === undefined || !Number.isFinite(value)) return "--";
  return value.toFixed(digits);
}

function displayAngle(rad) {
  if (!Number.isFinite(rad)) return "--";
  return unit === "rad" ? number(rad) : number(rad * 180 / Math.PI);
}

function setNotice(message, kind = "") {
  notice.textContent = message;
  notice.className = `notice ${kind}`;
}

function makeCell(className = "") {
  const cell = document.createElement("td");
  cell.className = className;
  return cell;
}

function createRows() {
  for (let id = 0; id < 12; id += 1) {
    const tr = document.createElement("tr");
    const idCell = makeCell();
    const idLabel = document.createElement("span");
    idLabel.className = "motor-id";
    idLabel.textContent = String(id);
    idCell.append(idLabel);

    const jointCell = makeCell("joint-name");
    jointCell.textContent = motorNames[id];

    const angleCell = makeCell("reading");
    const angleValue = document.createElement("span");
    const angleUnit = document.createElement("span");
    angleUnit.className = "unit";
    angleCell.append(angleValue, document.createTextNode(" "), angleUnit);

    const speedCell = makeCell("reading secondary");
    const speedValue = document.createElement("span");
    speedCell.append(speedValue, document.createTextNode(" "));
    const speedUnit = document.createElement("span");
    speedUnit.className = "unit";
    speedUnit.textContent = "rad/s";
    speedCell.append(speedUnit);

    const xmlCell = makeCell();
    const label = document.createElement("label");
    label.className = "angle-input";
    const input = document.createElement("input");
    input.type = "number";
    input.step = "0.0001";
    input.placeholder = "null";
    input.setAttribute("aria-label", `ID ${id} XML 关节角`);
    const xmlUnit = document.createElement("span");
    xmlUnit.className = "unit";
    label.append(input, xmlUnit);
    xmlCell.append(label);

    const directionCell = makeCell();
    const directionSelect = document.createElement("select");
    directionSelect.className = "direction-select";
    directionSelect.setAttribute("aria-label", `ID ${id} 电机方向`);
    for (const [value, text] of [["", "待标定"], ["1", "+1 同向"], ["-1", "-1 反向"]]) {
      const option = document.createElement("option");
      option.value = value;
      option.textContent = text;
      directionSelect.append(option);
    }
    directionSelect.addEventListener("change", () => {
      directions[id] = directionSelect.value === "" ? null : Number(directionSelect.value);
      updateRow(id);
    });
    directionCell.append(directionSelect);

    const offsetCell = makeCell("offset muted");
    const offsetValue = document.createElement("span");
    const offsetUnit = document.createElement("span");
    offsetUnit.className = "unit";
    offsetCell.append(offsetValue, document.createTextNode(" "), offsetUnit);

    const freezeCell = makeCell();
    const freezeButton = document.createElement("button");
    freezeButton.className = "freeze-button";
    freezeButton.type = "button";
    freezeButton.textContent = "固定";
    freezeButton.setAttribute("aria-label", `固定 ID ${id} 的反馈角度`);
    freezeCell.append(freezeButton);

    const statusCell = makeCell();
    const status = document.createElement("span");
    const statusDot = document.createElement("i");
    status.append(statusDot, document.createTextNode("等待反馈"));
    statusCell.append(status);
    tr.append(idCell, jointCell, angleCell, speedCell, xmlCell, directionCell, offsetCell, freezeCell, statusCell);
    motors.append(tr);

    input.addEventListener("input", () => {
      const value = input.value.trim();
      if (value === "") xmlAnglesRad[id] = null;
      else {
        const parsed = Number(value);
        xmlAnglesRad[id] = Number.isFinite(parsed)
          ? (unit === "rad" ? parsed : parsed * Math.PI / 180)
          : null;
      }
      updateRow(id);
    });

    freezeButton.addEventListener("click", () => setFrozen(id, !latest[id]?.frozen));
    rows.push({ angleValue, angleUnit, speedValue, input, xmlUnit, offsetCell,
      offsetValue, offsetUnit, freezeButton, status, statusDot });
  }
}

function updateRow(id) {
  const row = rows[id];
  const motor = latest[id];
  const hasAngle = motor && motor.has_feedback && (motor.frozen || !motor.stale);
  const feedback = hasAngle ? motor.angle_rad : null;
  const xml = xmlAnglesRad[id];
  const sign = directions[id];
  const canPreviewOffset = xml !== null && sign !== null && feedback !== null && motor.frozen;
  const offset = canPreviewOffset ? xml - sign * feedback : null;

  row.angleValue.textContent = displayAngle(feedback);
  row.angleUnit.textContent = unit;
  row.speedValue.textContent = motor && motor.has_feedback ? number(motor.speed_rad_s) : "--";
  row.xmlUnit.textContent = unit;
  row.offsetValue.textContent = xml !== null && !motor?.frozen
    ? "先固定"
    : xml !== null && sign === null ? "先选方向" : displayAngle(offset);
  row.offsetUnit.textContent = offset === null ? "" : unit;
  row.offsetCell.classList.toggle("muted", offset === null);
  row.freezeButton.textContent = motor?.frozen ? "解除" : "固定";
  row.freezeButton.classList.toggle("frozen", Boolean(motor?.frozen));
  row.freezeButton.disabled = !motor || (!motor.frozen && (!motor.has_feedback || motor.stale));
  row.freezeButton.setAttribute("aria-label", motor?.frozen
    ? `解除 ID ${id} 的角度冻结`
    : `固定 ID ${id} 的反馈角度`);

  let message = "等待反馈";
  let statusClass = "pending";
  if (motor?.error) { message = "故障"; statusClass = "error"; }
  else if (motor?.warning) { message = "警告"; statusClass = "error"; }
  else if (motor?.frozen) { message = "角度已固定"; statusClass = "frozen"; }
  else if (hasAngle) { message = "正常"; statusClass = "ok"; }
  row.status.className = `status ${statusClass}`;
  row.status.lastChild.textContent = message;
  row.statusDot.className = "";
}

function renderRows(forceInputRefresh = false) {
  if (rows.length === 0) createRows();
  for (let id = 0; id < 12; id += 1) {
    const input = rows[id].input;
    const displayed = xmlAnglesRad[id] === null
      ? ""
      : number(unit === "rad" ? xmlAnglesRad[id] : xmlAnglesRad[id] * 180 / Math.PI, 8);
    if ((forceInputRefresh || document.activeElement !== input) && input.value !== displayed) {
      input.value = displayed;
    }
    updateRow(id);
  }
}

async function refresh() {
  try {
    const response = await fetch("/api/state", { cache: "no-store" });
    if (!response.ok) throw new Error("状态读取失败");
    const data = await response.json();
    latest = data.motors;
    const ready = latest.filter(motor => motor.has_feedback && (motor.frozen || !motor.stale)).length;
    connection.className = data.mock
      ? "connection mock"
      : ready === 12 ? "connection online" : "connection partial";
    const label = data.mock ? `模拟数据 · ${ready}/12` : `${ready}/12 在线`;
    connection.innerHTML = `<span class="dot"></span><span>${label}</span>`;
    document.querySelector("#updated").textContent = `最后更新 ${new Date().toLocaleTimeString()}`;
    renderRows();
  } catch (error) {
    connection.className = "connection offline";
    connection.innerHTML = '<span class="dot"></span><span>后端未连接</span>';
    document.querySelector("#updated").textContent = "无法读取反馈";
  }
}

async function setFrozen(id, frozen) {
  const button = rows[id].freezeButton;
  button.disabled = true;
  try {
    const body = new URLSearchParams({ id: String(id), frozen: frozen ? "1" : "0" });
    const response = await fetch("/api/freeze", { method: "POST", body });
    if (!response.ok) throw new Error(await response.text());
    latest = (await response.json()).motors;
    setNotice(frozen ? `ID ${id} 已锁存反馈角度。` : `ID ${id} 已恢复实时反馈。`, "success");
    renderRows();
  } catch (error) {
    setNotice(String(error.message || error).replace(/^request failed: /, ""), "error");
    await refresh();
  }
}

document.querySelectorAll(".unit-button").forEach(button => button.addEventListener("click", () => {
  unit = button.dataset.unit;
  document.querySelectorAll(".unit-button").forEach(item => item.classList.toggle("active", item === button));
  renderRows(true);
}));

document.querySelector("#generate").addEventListener("click", async () => {
  const fields = new URLSearchParams({ unit });
  xmlAnglesRad.forEach((value, id) => {
    fields.set(`xml_${id}`, value === null ? "" : String(unit === "rad" ? value : value * 180 / Math.PI));
    fields.set(`sign_${id}`, directions[id] === null ? "" : String(directions[id]));
  });
  const button = document.querySelector("#generate");
  button.disabled = true;
  setNotice("正在读取最新反馈并生成文件…");
  try {
    const response = await fetch("/api/generate", { method: "POST", body: fields });
    if (!response.ok) throw new Error(await response.text());
    const blob = await response.blob();
    const disposition = response.headers.get("Content-Disposition") || "";
    const match = disposition.match(/filename="([^"]+)"/);
    const filename = match ? match[1] : "motor_offsets.txt";
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.click();
    URL.revokeObjectURL(link.href);
    setNotice(`已生成 ${filename}，文件同时保存在后端输出目录。`, "success");
  } catch (error) {
    setNotice(String(error.message || error).replace(/^request failed: /, ""), "error");
  } finally {
    button.disabled = false;
  }
});

renderRows();
refresh();
setInterval(refresh, 200);
