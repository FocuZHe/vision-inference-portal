export type Box = { box: [number, number, number, number]; label: string; confidence?: number };
export type GroundTruth = { dataset_id: string; name: string; image_id: number; width: number; height: number; boxes: Box[] };

export function cocoBoxes(truth: GroundTruth): Box[] {
  return truth.boxes.map(({ box: [x, y, w, h], label }) => ({ label, box: [x, y, x + w, y + h] }));
}

export function scaleBoxes(boxes: Box[], scaleX: number, scaleY: number): Box[] {
  return boxes.map(({ box: [x1, y1, x2, y2], ...rest }) => ({
    ...rest, box: [x1 * scaleX, y1 * scaleY, x2 * scaleX, y2 * scaleY],
  }));
}

function overlap(a: Box['box'], b: Box['box']) {
  const area = (box: Box['box']) => Math.max(0, box[2] - box[0]) * Math.max(0, box[3] - box[1]);
  const intersection = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
    Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return intersection / Math.max(1, area(a) + area(b) - intersection);
}

export function scoreBoxes(predictions: Box[], truth: GroundTruth, width: number, height: number) {
  const remaining = cocoBoxes(truth);
  const boxes = scaleBoxes(predictions, truth.width / width, truth.height / height)
    .sort((a, b) => (b.confidence ?? 0) - (a.confidence ?? 0));
  for (const box of boxes) {
    const ious = remaining.map(candidate => overlap(box.box, candidate.box));
    const best = Math.max(...ious);
    if (best >= 0.5) remaining.splice(ious.indexOf(best), 1);
  }
  const matched = truth.boxes.length - remaining.length;
  return { matched, missed: remaining.length, extra: boxes.length - matched };
}

export function drawBoxes(context: CanvasRenderingContext2D, boxes: Box[], color: string, dashed = false) {
  const fontSize = Math.max(12, Math.round(context.canvas.width / 72));
  context.save();
  context.font = `600 ${fontSize}px Microsoft YaHei, sans-serif`;
  context.lineWidth = Math.max(2, context.canvas.width / 480);
  context.strokeStyle = color;
  context.setLineDash(dashed ? [7, 4] : []);
  for (const { box: [x1, y1, x2, y2], label, confidence } of boxes) {
    const caption = confidence === undefined ? label : `${label} ${(confidence * 100).toFixed(1)}%`;
    const textY = Math.max(0, y1 - fontSize - 5);
    context.strokeRect(x1, y1, x2 - x1, y2 - y1);
    context.fillStyle = color;
    context.fillRect(x1, textY, context.measureText(caption).width + 12, fontSize + 5);
    context.fillStyle = '#0b241c';
    context.fillText(caption, x1 + 6, textY + fontSize);
  }
  context.restore();
}

type KeyBox = Box & { frame: number; outside: boolean };
export type VideoLabels = { width: number; height: number; tracks: KeyBox[][] };

export function readCvat(text: string): VideoLabels {
  const xml = new DOMParser().parseFromString(text, 'application/xml');
  if (xml.querySelector('parsererror') || xml.documentElement.localName !== 'annotations') {
    throw new Error('请选择 CVAT for video 1.1 导出的 XML。');
  }
  const width = Number(xml.querySelector('original_size > width')?.textContent);
  const height = Number(xml.querySelector('original_size > height')?.textContent);
  const tracks = [...xml.querySelectorAll('annotations > track')];
  if (!(width > 0 && height > 0) || !tracks.length) throw new Error('CVAT XML 需要原始尺寸及矩形轨迹。');
  let total = 0;
  const data = tracks.map(track => {
    const label = track.getAttribute('label')?.trim();
    const boxes = Array.from(track.children).filter(shape => shape.localName === 'box');
    if (!label || !boxes.length || (total += boxes.length) > 20000) throw new Error('标注需要矩形轨迹，最多 20,000 个关键框。');
    const keys = boxes.map(shape => {
      const number = (key: string) => shape.hasAttribute(key) ? Number(shape.getAttribute(key)) : NaN;
      const frame = number('frame');
      const box: Box['box'] = [number('xtl'), number('ytl'), number('xbr'), number('ybr')];
      if (!Number.isInteger(frame) || frame < 0 || box.some(v => !Number.isFinite(v))
          || box[0] < 0 || box[1] < 0 || box[2] > width || box[3] > height
          || box[0] >= box[2] || box[1] >= box[3]) throw new Error('标注包含无效帧号或超出画面范围的矩形。');
      return { label, box, frame, outside: shape.getAttribute('outside') === '1' };
    }).sort((a, b) => a.frame - b.frame);
    if (keys.some((shape, index) => index > 0 && keys[index - 1].frame === shape.frame)) throw new Error('一个轨迹中出现重复帧号。');
    return keys;
  });
  return { width, height, tracks: data };
}

export function boxesAtFrame(labels: VideoLabels, frame: number): Box[] {
  return labels.tracks.flatMap(track => {
    let start = 0;
    let end = track.length;
    while (start < end) {
      const mid = Math.floor((start + end) / 2);
      if (track[mid].frame <= frame) start = mid + 1;
      else end = mid;
    }
    const index = start - 1;
    const left = track[index];
    if (!left || left.outside) return [];
    const right = track[index + 1];
    if (!right) return [left];
    const progress = (frame - left.frame) / (right.frame - left.frame);
    const box = left.box.map((coordinate, i) => coordinate + (right.box[i] - coordinate) * progress) as Box['box'];
    return [{ label: left.label, box }];
  });
}
