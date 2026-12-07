import { Image } from '../Image.ts';
import { getClamp } from '../utils/clamp.ts';
import { round } from '../utils/round.ts';

/**
 * Fast separable convolution for an 8-bit single-channel (`GREY`) image with
 * `reflect101` borders.
 *
 * The generic `separableConvolution` path is intentionally general:
 * it extends the border into a new `Image`, copies rows through
 * `Image.getValue`, and runs the taps through `ml-convolution`'s
 * `DirectConvolution` on boxed arrays. For the common GREY 8-bit case the
 * whole pipeline can run directly on the underlying typed arrays while
 * keeping the exact same computation order:
 *
 * 1. Horizontal pass: for every extended row, accumulate the kernel taps in
 *    kernel order (`j = 0 .. n-1`) into a `Float64` intermediate.
 * 2. Vertical pass: for every output column, accumulate the intermediate
 *    values in kernel order.
 * 3. Clamp to `[0, 255]` and apply the same half-to-even {@link round}.
 *
 * The `reflect101` coordinate mapping is the same as
 * `interpolateReflect101Point` (the caller only activates this path when
 * the kernel radius is smaller than both dimensions, so the reflected
 * coordinates stay inside the source image).
 * @param image - Source GREY 8-bit image.
 * @param kernelX - Horizontal 1D kernel (odd length).
 * @param kernelY - Vertical 1D kernel (odd length).
 * @returns A new GREY 8-bit image with the convolved values.
 */
export function separableConvolutionGrey8Reflect101(
  image: Image,
  kernelX: number[],
  kernelY: number[],
): Image {
  const width = image.width;
  const height = image.height;
  const source = image.getRawImage().data as Uint8Array;

  const radiusX = (kernelX.length - 1) / 2;
  const radiusY = (kernelY.length - 1) / 2;
  const extendedWidth = width + radiusX * 2;
  const extendedHeight = height + radiusY * 2;

  // Map every extended coordinate to its source coordinate under reflect101.
  const mapColumn = new Int32Array(extendedWidth);
  for (let column = 0; column < extendedWidth; column++) {
    mapColumn[column] = reflect101Point(column - radiusX, width);
  }
  const mapRow = new Int32Array(extendedHeight);
  for (let row = 0; row < extendedHeight; row++) {
    mapRow[row] = reflect101Point(row - radiusY, height);
  }

  // Float64 intermediate holding the horizontal pass results, indexed as
  // `extendedRow * width + outputColumn` (same layout as the generic path's
  // `convolvedData`).
  const intermediate = new Float64Array(width * extendedHeight);
  const resultData = new Uint8Array(width * height);
  const clamp = getClamp(image);

  if (kernelX.length === 5 && kernelY.length === 5) {
    convolveFiveTaps(
      source,
      intermediate,
      resultData,
      mapColumn,
      mapRow,
      kernelX,
      kernelY,
      width,
      height,
      extendedHeight,
      clamp,
    );
  } else {
    convolveGeneric(
      source,
      intermediate,
      resultData,
      mapColumn,
      mapRow,
      kernelX,
      kernelY,
      width,
      height,
      extendedHeight,
      clamp,
    );
  }

  return new Image(width, height, {
    colorModel: image.colorModel,
    bitDepth: image.bitDepth,
    data: resultData,
  });
}

type ClampFunction = (value: number) => number;

// Specialized path for the work-order kernel: sigma = 2, size = 5
// (radius 2, five taps). The five terms are written out explicitly but keep
// the left-to-right accumulation order of the generic tap loop, so the
// rounded bytes are identical.
function convolveFiveTaps(
  source: Uint8Array,
  intermediate: Float64Array,
  resultData: Uint8Array,
  mapColumn: Int32Array,
  mapRow: Int32Array,
  kernelX: number[],
  kernelY: number[],
  width: number,
  height: number,
  extendedHeight: number,
  clamp: ClampFunction,
): void {
  const kx0 = kernelX[0];
  const kx1 = kernelX[1];
  const kx2 = kernelX[2];
  const kx3 = kernelX[3];
  const kx4 = kernelX[4];
  const ky0 = kernelY[0];
  const ky1 = kernelY[1];
  const ky2 = kernelY[2];
  const ky3 = kernelY[3];
  const ky4 = kernelY[4];

  // Horizontal pass: extended rows -> one valid output column each.
  for (let row = 0; row < extendedHeight; row++) {
    const sourceRowOffset = mapRow[row] * width;
    const intermediateRowOffset = row * width;
    for (let column = 0; column < width; column++) {
      const c0 = mapColumn[column];
      const c1 = mapColumn[column + 1];
      const c2 = mapColumn[column + 2];
      const c3 = mapColumn[column + 3];
      const c4 = mapColumn[column + 4];
      intermediate[intermediateRowOffset + column] =
        source[sourceRowOffset + c0] * kx0 +
        source[sourceRowOffset + c1] * kx1 +
        source[sourceRowOffset + c2] * kx2 +
        source[sourceRowOffset + c3] * kx3 +
        source[sourceRowOffset + c4] * kx4;
    }
  }

  // Vertical pass: output rows read the five intermediate rows around them.
  for (let column = 0; column < width; column++) {
    for (let row = 0; row < height; row++) {
      const offset = row * width + column;
      const value =
        intermediate[offset] * ky0 +
        intermediate[offset + width] * ky1 +
        intermediate[offset + width * 2] * ky2 +
        intermediate[offset + width * 3] * ky3 +
        intermediate[offset + width * 4] * ky4;
      resultData[row * width + column] = round(clamp(value));
    }
  }
}

// Generic typed-array path for any odd kernel length. Accumulation order is
// the same as `DirectConvolution._convolutionBorderCut`.
function convolveGeneric(
  source: Uint8Array,
  intermediate: Float64Array,
  resultData: Uint8Array,
  mapColumn: Int32Array,
  mapRow: Int32Array,
  kernelX: number[],
  kernelY: number[],
  width: number,
  height: number,
  extendedHeight: number,
  clamp: ClampFunction,
): void {
  const kernelXLength = kernelX.length;
  for (let row = 0; row < extendedHeight; row++) {
    const sourceRowOffset = mapRow[row] * width;
    const intermediateRowOffset = row * width;
    for (let column = 0; column < width; column++) {
      let value = 0;
      for (let tap = 0; tap < kernelXLength; tap++) {
        value +=
          source[sourceRowOffset + mapColumn[column + tap]] * kernelX[tap];
      }
      intermediate[intermediateRowOffset + column] = value;
    }
  }

  const kernelYLength = kernelY.length;
  for (let column = 0; column < width; column++) {
    for (let row = 0; row < height; row++) {
      let value = 0;
      for (let tap = 0; tap < kernelYLength; tap++) {
        value += intermediate[(row + tap) * width + column] * kernelY[tap];
      }
      resultData[row * width + column] = round(clamp(value));
    }
  }
}

/**
 * Reflect101 mapping, identical to `interpolateReflect101Point`.
 * @param point - Coordinate in the extended (possibly out-of-range) axis.
 * @param length - Length of the source axis.
 * @returns Mapped coordinate inside `[0, length - 1]`.
 */
function reflect101Point(point: number, length: number): number {
  if (point >= 0 && point < length) {
    return point;
  }
  if (point < 0) {
    return -point;
  }
  return length + length - 2 - point;
}
