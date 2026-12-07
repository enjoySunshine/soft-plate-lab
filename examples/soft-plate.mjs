import { createHash } from 'node:crypto';

import { Image } from '../lib/index.js';

const width = 640;
const height = 480;
const data = new Uint8Array(width * height);
for (let i = 0; i < data.length; i++) data[i] = (i * 17) & 255;
const plate = new Image(width, height, { colorModel: 'GREY', data });

plate.gaussianBlur({ sigma: 2, size: 5 });
const times = [];
let out;
for (let i = 0; i < 5; i++) {
  const start = process.hrtime.bigint();
  out = plate.gaussianBlur({ sigma: 2, size: 5 });
  times.push(Number(process.hrtime.bigint() - start) / 1e6);
}
const ordered = times.slice().sort((a, b) => a - b);
const view = out.getRawImage().data;
const raw = Buffer.from(view.buffer, view.byteOffset, view.byteLength);
const digest = createHash('sha256').update(raw).digest('hex');
console.log('ms', ordered[2].toFixed(1));
console.log('px', out.getValue(10, 10, 0), out.getValue(100, 100, 0), out.getValue(320, 240, 0));
console.log('sha', digest);
