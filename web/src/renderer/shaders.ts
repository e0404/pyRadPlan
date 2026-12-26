/** GLSL ES 3.00 sources of the slice program. */

export type SamplerKind = "f" | "i" | "u";

const SAMPLER: Record<SamplerKind, string> = {
  f: "sampler3D",
  i: "isampler3D",
  u: "usampler3D",
};

export const VERTEX_SHADER = `#version 300 es
// Full-screen triangle; the fragment shader works in canvas pixels.
void main() {
  vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
  gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

export function fragmentShader(ct: SamplerKind, qty: SamplerKind): string {
  return `#version 300 es
precision highp float;
precision highp int;
precision highp sampler3D;
precision highp isampler3D;
precision highp usampler3D;

uniform ${SAMPLER[ct]} uCt;
uniform ${SAMPLER[qty]} uQty;
uniform sampler2D uCtLut;
uniform sampler2D uQtyLut;

uniform mat3 uFragToSlice;
uniform vec2 uSliceSize;
uniform ivec3 uCtOrigin;
uniform ivec3 uCtDirH;
uniform ivec3 uCtDirV;
uniform ivec3 uQtyOrigin;
uniform ivec3 uQtyDirH;
uniform ivec3 uQtyDirV;
// A quantity on another grid than the CT (mode 1: nearest voxel, 2: trilinear; 0: same grid, the
// texel mapping above): CT voxel -> continuous quantity index q = c * ratio + bias per axis.
uniform int uQtyMode;
uniform ivec3 uQtyCtOrigin;
uniform ivec3 uQtyCtDirH;
uniform ivec3 uQtyCtDirV;
uniform vec3 uQtyRatio;
uniform vec3 uQtyBias;
uniform vec3 uQtySize;
uniform vec2 uCtWindow;
uniform vec2 uQtyWindow;
uniform float uOpacity;
uniform bool uShowCt;
uniform bool uShowQty;
uniform vec3 uBackground;

out vec4 outColor;

// Same as pyqtgraph's ImageItem: levels -> 256-entry LUT, values clamped to the ends.
int lutIndex(float v, vec2 win) {
  float w = win.y - win.x;
  float t = w > 0.0 ? (v - win.x) / w : (v > win.x ? 1.0 : 0.0);
  return int(clamp(floor(t * 256.0), 0.0, 255.0));
}

float qtyAt(ivec3 t) {
  return float(texelFetch(uQty, t, 0).r);
}

// Same as pyRadPlan.core.xp_utils blend: an exactly sampled voxel ignores its (possibly NaN) neighbour.
float blend(float a, float b, float t) {
  return t == 0.0 ? a : a + (b - a) * t;
}

// The quantity at the continuous CT voxel index c, as the resampling onto the CT grid with the
// extrapolation value 0: outside beyond half a voxel of the outer voxel centres, the edge voxel within.
float qtyOnCt(vec3 c) {
  vec3 q = c * uQtyRatio + uQtyBias;
  if (any(lessThan(q, vec3(-0.5))) || any(greaterThanEqual(q, uQtySize - 0.5))) return 0.0;
  q = clamp(q, vec3(0.0), uQtySize - 1.0);
  if (uQtyMode == 1) return qtyAt(ivec3(floor(q + 0.5)));
  ivec3 lo = ivec3(floor(q));
  ivec3 hi = min(lo + 1, ivec3(uQtySize) - 1);
  vec3 w = q - vec3(lo);
  float x00 = blend(qtyAt(ivec3(lo.x, lo.y, lo.z)), qtyAt(ivec3(hi.x, lo.y, lo.z)), w.x);
  float x10 = blend(qtyAt(ivec3(lo.x, hi.y, lo.z)), qtyAt(ivec3(hi.x, hi.y, lo.z)), w.x);
  float x01 = blend(qtyAt(ivec3(lo.x, lo.y, hi.z)), qtyAt(ivec3(hi.x, lo.y, hi.z)), w.x);
  float x11 = blend(qtyAt(ivec3(lo.x, hi.y, hi.z)), qtyAt(ivec3(hi.x, hi.y, hi.z)), w.x);
  return blend(blend(x00, x10, w.y), blend(x01, x11, w.y), w.z);
}

void main() {
  vec2 uv = (uFragToSlice * vec3(gl_FragCoord.xy, 1.0)).xy;
  if (uv.x < 0.0 || uv.y < 0.0 || uv.x >= uSliceSize.x || uv.y >= uSliceSize.y) {
    outColor = vec4(uBackground, 1.0);
    return;
  }
  ivec2 iuv = ivec2(floor(uv));
  vec3 color = vec3(0.0);
  if (uShowCt) {
    ivec3 t = uCtOrigin + iuv.x * uCtDirH + iuv.y * uCtDirV;
    float hu = float(texelFetch(uCt, t, 0).r);
    color = texelFetch(uCtLut, ivec2(lutIndex(hu, uCtWindow), 0), 0).rgb;
  }
  if (uShowQty) {
    float q;
    if (uQtyMode == 0) {
      q = qtyAt(uQtyOrigin + iuv.x * uQtyDirH + iuv.y * uQtyDirV);
    } else {
      // Interpolated at the centre of the CT voxel; nearest at the fragment itself, so that the
      // blocks have the exact edges of the quantity's voxels.
      vec2 c = uQtyMode == 1 ? uv - 0.5 : vec2(iuv);
      q = qtyOnCt(vec3(uQtyCtOrigin) + c.x * vec3(uQtyCtDirH) + c.y * vec3(uQtyCtDirV));
    }
    // Zero is transparent, as the Qt viewer sets it to NaN before display.
    if (q != 0.0 && !isnan(q)) {
      vec3 c = texelFetch(uQtyLut, ivec2(lutIndex(q, uQtyWindow), 0), 0).rgb;
      color = mix(color, c, uOpacity);
    }
  }
  outColor = vec4(color, 1.0);
}
`;
}
