(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.DragWarp = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const smooth = t => t * t * (3 - 2 * t);

  function prepare(rgba, w, h, mask = null) {
    if (!Number.isInteger(w) || !Number.isInteger(h) || w < 1 || h < 1 ||
        rgba.length !== w * h * 4 || (mask && mask.length !== w * h)) {
      throw new RangeError('Invalid image or mask dimensions');
    }
    const src = new Uint8ClampedArray(rgba);
    const m = mask ? new Uint8Array(mask) : null;
    const state = { src, w, h, mask: m, background: null, bounds: null, distance: null, center: null, area: 0 };
    if (!m) return state;
    const n = w * h, queue = new Int32Array(n), nearest = new Int32Array(n);
    const dist = new Int32Array(n);
    nearest.fill(-1);
    let head = 0, tail = 0, x0 = w, y0 = h, x1 = -1, y1 = -1;
    let weight = 0, sumX = 0, sumY = 0, area = 0;
    for (let i = 0; i < n; i++) {
      if (!m[i]) {
        nearest[i] = i;
        queue[tail++] = i;
      } else {
        const x = i % w, y = Math.floor(i / w);
        area++; weight += m[i]; sumX += x * m[i]; sumY += y * m[i];
        x0 = Math.min(x0, x); y0 = Math.min(y0, y);
        x1 = Math.max(x1, x); y1 = Math.max(y1, y);
      }
    }
    state.bounds = [x0, y0, x1, y1];
    state.area = area;
    if (weight) state.center = { x: sumX / weight, y: sumY / weight };
    // Propagate the closest known background color and distance into the mask.
    while (head < tail) {
      const i = queue[head++], x = i % w;
      const visit = j => {
        if (nearest[j] !== -1) return;
        nearest[j] = nearest[i]; dist[j] = dist[i] + 1; queue[tail++] = j;
      };
      if (x) visit(i - 1);
      if (x + 1 < w) visit(i + 1);
      if (i >= w) visit(i - w);
      if (i + w < n) visit(i + w);
    }
    state.distance = dist;
    // Outside distance for a smooth rotation field near an attachment.
    const exterior = new Int32Array(n);
    head=tail=0;
    for(let i=0;i<n;i++){if(m[i])queue[tail++]=i;else exterior[i]=n}
    while(head<tail){
      const i=queue[head++],x=i%w;
      for(const j of [x?i-1:-1,x<w-1?i+1:-1,i-w,i+w])
        if(exterior[j]===n){exterior[j]=exterior[i]+1;queue[tail++]=j}
    }
    state.exterior=exterior;
    const bg = new Uint8ClampedArray(src);
    // Keep the antialiased fringe out of the fill samples. Diffuse into a
    // padded hole. The optional edge cleanup only uses its inner margin.
    const holes = [];
    const pad = Math.min(5, Math.floor(Math.min(w,h)/110));
    let holeMask = m;
    for(let step=0;step<pad;step++) {
      const next = new Uint8Array(holeMask);
      for(let y=Math.max(0,y0-pad);y<=Math.min(h-1,y1+pad);y++)
        for(let x=Math.max(0,x0-pad);x<=Math.min(w-1,x1+pad);x++){
          const i=y*w+x;
          if(holeMask[i]||(x&&holeMask[i-1])||(x+1<w&&holeMask[i+1])||holeMask[i-w]||holeMask[i+w])next[i]=255;
        }
      if(!next.includes(0))break;
      holeMask=next;
    }
    if(holeMask!==m){
      head=tail=0;nearest.fill(-1);
      for(let i=0;i<n;i++)if(!holeMask[i]){nearest[i]=i;queue[tail++]=i}
      while(head<tail){
        const i=queue[head++],x=i%w;
        for(const j of [x?i-1:-1,x<w-1?i+1:-1,i-w,i+w])
          if(nearest[j]===-1){nearest[j]=nearest[i];queue[tail++]=j}
      }
    }
    for (let i = 0; i < n; i++) if (holeMask[i]) {
      holes.push(i);
      const j = nearest[i];
      if (j >= 0) for (let c = 0; c < 4; c++) bg[4*i+c] = src[4*j+c];
      else for (let c = 0; c < 4; c++) bg[4*i+c] = 0;
    }
    // Relax the extension against fixed original edge pixels. This inexpensive
    // harmonic fill is prepared once per selection, never during a drag.
    const scratch = new Uint8ClampedArray(bg);
    for (let pass = 0; pass < 32; pass++) {
      for (const i of holes) {
        const x = i % w, y = Math.floor(i / w);
        const a = x ? i-1 : i, b = x+1 < w ? i+1 : i;
        const d = y ? i-w : i, e = y+1 < h ? i+w : i;
        for (let c = 0; c < 4; c++)
          scratch[4*i+c] = (bg[4*a+c]+bg[4*b+c]+bg[4*d+c]+bg[4*e+c]) / 4;
      }
      for (const i of holes) for (let c = 0; c < 4; c++) bg[4*i+c] = scratch[4*i+c];
    }
    state.background = bg;
    return state;
  }

  // Estimate the unoccluded surface from a ring outside the contact shadow.
  // Trim outliers on each fit so nearby objects do not set the lighting slope.
  function fitSurface(s, box, reach) {
    const { w, src, exterior } = s;
    const [l, t, r, b] = box, samples = [];
    const stride = Math.max(1, Math.floor(Math.sqrt((r-l+1)*(b-t+1)/5000)));
    for (let y=t; y<=b; y+=stride) for (let x=l; x<=r; x+=stride) {
      const i = y*w+x;
      if (exterior[i] >= 0.65*reach && exterior[i] <= reach && src[4*i+3] === 255) samples.push(i);
    }
    if (samples.length < 40) return null;
    // Start near the dominant color. Otherwise a single saturated neighbor
    // can tilt the first fit enough to discard most of the actual surface.
    const medians = [0,1,2].map(c =>
      samples.map(i => src[4*i+c]).sort((a,b) => a-b)[samples.length >> 1]);
    let keep = samples.filter(i => medians.every((v,c) => Math.abs(src[4*i+c]-v) <= 24));
    if (keep.length < samples.length*0.60) return null;
    let planes;
    for (const limit of [20, 10, 6, 0]) {
      let x0=0, y0=0, xx=0, xy=0, yy=0;
      for (const i of keep) { x0 += i%w; y0 += Math.floor(i/w); }
      x0 /= keep.length;
      y0 /= keep.length;
      for (const i of keep) {
        const x=i%w-x0, y=Math.floor(i/w)-y0;
        xx += x*x; xy += x*y; yy += y*y;
      }
      const det = xx*yy-xy*xy;
      if (det <= 0) return null;
      const n = keep.length;
      planes = [0,1,2].map(c => {
        let sum=0, vx=0, vy=0;
        for (const i of keep) {
          const value = src[4*i+c];
          sum += value;
          vx += value*(i%w-x0);
          vy += value*(Math.floor(i/w)-y0);
        }
        const ax=(vx*yy-vy*xy)/det, ay=(vy*xx-vx*xy)/det;
        return (x,y) => sum/n + ax*(x-x0) + ay*(y-y0);
      });
      if (!limit) break;
      keep = samples.filter(i => planes.every((plane,c) =>
        Math.abs(plane(i%w, Math.floor(i/w)) - src[4*i+c]) <= limit));
      if (keep.length < samples.length*0.60) return null;
      // Include well-lit patches closer to the object for the final fit.
      // They are often less affected by the shadows of neighboring objects.
      if (limit === 6) {
        for (let y=t; y<=b; y+=stride) for (let x=l; x<=r; x+=stride) {
          const i=y*w+x;
          if (exterior[i] < 0.25*reach || exterior[i] >= 0.65*reach || src[4*i+3] !== 255) continue;
          if (planes.every((plane,c) => {
            const diff=src[4*i+c]-plane(x,y);
            return diff >= -1 && diff <= 8;
          })) keep.push(i);
        }
      }
    }
    return planes;
  }

  // Infer a soft attenuation mask only for smooth, opaque surfaces. Keep the
  // foreground separate: the shadow must darken the new surface, not paste it.
  function separateShadow(s) {
    const { src, mask, exterior, w, h, bounds, area } = s;
    if (area < 60 || area > w*h*0.4) return null;
    const reach = clamp(Math.round(Math.sqrt(area)*0.7), 24, 160);
    const l=Math.max(0,bounds[0]-reach), t=Math.max(0,bounds[1]-reach);
    const r=Math.min(w-1,bounds[2]+reach), b=Math.min(h-1,bounds[3]+reach);
    const width=r-l+1, length=width*(b-t+1);
    if (length > 2000000) return null;
    const planes = fitSurface(s, [l,t,r,b], reach);
    if (!planes) return null;
    const [red,green,blue] = planes;
    const strength = new Float32Array(length);
    const queue = new Int32Array(length), seen = new Uint8Array(length);
    const seeds = [];
    let support=0, boundary=0;
    for (let y=t; y<=b; y++) for (let x=l; x<=r; x++) {
      const i=y*w+x, j=(y-t)*width+x-l, d=exterior[i], p=4*i;
      if (d > reach) continue;
      if ((mask[i] && mask[i] !== 255) || (d <= 3 && src[p+3] !== 255)) return null;
      if (!d || src[p+3] !== 255) continue;
      if (d === 3) boundary++;
      const R=red(x,y), G=green(x,y), B=blue(x,y), sum=R+G+B;
      if (sum < 120 || Math.min(R,G,B) < 0 || Math.max(R,G,B) > 260) continue;
      const ratio = (src[p]+src[p+1]+src[p+2])/sum;
      if (ratio < 0.45 || ratio > 1.06 || Math.max(Math.abs(src[p]-ratio*R),
          Math.abs(src[p+1]-ratio*G), Math.abs(src[p+2]-ratio*B)) > 9) continue;
      if (d === 3) support++;
      // Subtract a small noise floor continuously so the outer edge of
      // the reconstructed surface does not develop a dark contour.
      const loss = (1-ratio)*sum/3, noise = 1.5;
      if (loss <= noise) continue;
      strength[j] = (loss-noise)*3/sum*smooth(clamp((reach-d)/(0.32*reach),0,1));
      if (d >= 2 && d <= 5 && loss > 13) seeds.push(j);
    }
    if (!boundary || support < 0.7*boundary || seeds.length < Math.max(6, boundary*0.04)) return null;
    // A gray object can also match the surface chromaticity. Require a
    // connected fade into the lit surface before accepting each component.
    let accepted=0;
    for (const seed of seeds) {
      if (seen[seed]) continue;
      let head=0, tail=0, soft=0;
      seen[seed]=1;
      queue[tail++]=seed;
      while (head < tail) {
        const j=queue[head++], x=j%width, y=Math.floor(j/width);
        const d=exterior[(t+y)*w+l+x];
        if (d > 2 && d < 0.68*reach && strength[j] < 0.05) soft++;
        for (const k of [x ? j-1 : -1, x+1 < width ? j+1 : -1, j-width, j+width]) {
          if (!seen[k] && strength[k] > 0 && Math.abs(strength[k]-strength[j]) < 0.075) {
            seen[k]=1;
            queue[tail++]=k;
          }
        }
      }
      if (soft < Math.max(4, tail*0.03)) continue;
      for (let k=0; k<tail; k++) seen[queue[k]]=2;
      accepted+=tail;
    }
    if (accepted < Math.max(12, boundary*0.1)) return null;
    // Count the union once to bound the cached layer even for large masks.
    let count=0;
    for (let j=0; j<length; j++) {
      if (seen[j] === 2 || exterior[(t+Math.floor(j/width))*w+l+j%width] <= 2) count++;
    }
    const indices = new Int32Array(count), opacity = new Float32Array(count);
    const plate = new Uint8ClampedArray(3*count);
    let offset=0;
    for (let y=t; y<=b; y++) for (let x=l; x<=r; x++) {
      const i=y*w+x, j=(y-t)*width+x-l, d=exterior[i];
      if (d > 2 && seen[j] !== 2) continue;
      let alpha = seen[j] === 2 ? strength[j] : 0;
      // The one-pixel fringe can contain foreground color. Borrow the
      // adjacent shadow there instead of turning the fringe into a dark line.
      if (d === 1) {
        let weight=0, sum=0;
        for (let v=Math.max(t,y-2); v<=Math.min(b,y+2); v++)
          for (let u=Math.max(l,x-2); u<=Math.min(r,x+2); u++) {
            const k=(v-t)*width+u-l;
            if (exterior[v*w+u] === 2) { weight++; if (seen[k] === 2) sum+=strength[k]; }
          }
        if (weight) alpha=sum/weight;
      }
      indices[offset]=i;
      opacity[offset]=alpha;
      for (let c=0; c<3; c++) plate[3*offset+c] = d <= 2 ? planes[c](x,y) : src[4*i+c]/(1-alpha);
      offset++;
    }
    return { indices, opacity, plate, planes };
  }

  function moveShadow(s, out, dx, dy) {
    const { w, h } = s;
    const { indices, opacity, plate, planes } = s.shadow;
    // Restore first so overlapping footprints cannot compound the old shadow.
    for (let j=0; j<indices.length; j++) {
      const p=4*indices[j];
      for (let c=0; c<3; c++) out[p+c]=plate[3*j+c];
    }
    for (let j=0; j<indices.length; j++) {
      if (!opacity[j]) continue;
      const i=indices[j], x=i%w+dx, y=Math.floor(i/w)+dy;
      if (x<0 || x>=w || y<0 || y>=h) continue;
      const p=4*(y*w+x);
      if (out[p+3] !== 255) continue;
      const dr=out[p]-planes[0](x,y), dg=out[p+1]-planes[1](x,y), db=out[p+2]-planes[2](x,y);
      if (Math.max(dr,dg,db)-Math.min(dr,dg,db) > 16) continue;
      const delta = Math.max(Math.abs(dr), Math.abs(dg), Math.abs(db));
      const transmission = 1-opacity[j]*smooth(clamp((30-delta)/16,0,1));
      for (let c=0;c<3;c++) out[p+c]*=transmission;
    }
  }

  function render(s, opts = {}) {
    const { src, w, h, mask, background, bounds, distance } = s;
    const out = new Uint8ClampedArray(src);
    const { mode = 'move', x = 0, y = 0, dx = 0, dy = 0,
      cx = x, cy = y, angle = 0, radius = 80 } = opts;
    if (mode === 'rotate' ? !angle : (!dx && !dy)) return out;
    if (!['move', 'rotate', 'bend'].includes(mode)) throw new RangeError('Unknown warp mode');
    const r = Math.max(1, radius), co = Math.cos(angle), si = Math.sin(angle);
    // For a connected pivot, carry the context along with the foreground
    // and smoothly bring displacement to zero beyond its silhouette.
    if(mask && mode==='rotate' && opts.connected && Math.abs(angle)<0.46){
      const width=Math.max(10,2.5*Math.abs(angle)*Math.hypot(Math.max(cx-bounds[0],bounds[2]-cx),Math.max(cy-bounds[1],bounds[3]-cy)));
      for(let y=0;y<h;y++)for(let x=0;x<w;x++){
        const rx=cx+co*(x-cx)+si*(y-cy),ry=cy-si*(x-cx)+co*(y-cy);
        const ix=clamp(Math.round(rx),0,w-1),iy=clamp(Math.round(ry),0,h-1);
        const dist=s.exterior[iy*w+ix]+Math.abs(rx-ix)+Math.abs(ry-iy);
        if(dist>=width)continue;
        const f=1-smooth(Math.max(0,dist-1)/width);
        const sx=clamp(x+f*(rx-x),0,w-1),sy=clamp(y+f*(ry-y),0,h-1);
        const lx=Math.floor(sx),ly=Math.floor(sy),fx=sx-lx,fy=sy-ly;
        const i=4*(ly*w+lx),j=4*(y*w+x),right=lx<w-1?4:0,below=ly<h-1?4*w:0;
        for(let k=0;k<4;k++)out[j+k]=(1-fy)*((1-fx)*src[i+k]+fx*src[i+right+k])+fy*((1-fx)*src[i+below+k]+fx*src[i+right+below+k]);
      }
      return out;
    }
    if (mask && mode !== 'bend') {
      const [l, t, right, bottom] = bounds;
      if (right < l) return out;
      let minX = w, minY = h, maxX = -1, maxY = -1;
      for (const px of [l-1, right+1]) for (const py of [t-1, bottom+1]) {
        const nx = mode === 'rotate' ? cx + co*(px-cx)-si*(py-cy) : px+dx;
        const ny = mode === 'rotate' ? cy + si*(px-cx)+co*(py-cy) : py+dy;
        minX = Math.min(minX,nx); maxX = Math.max(maxX,nx);
        minY = Math.min(minY,ny); maxY = Math.max(maxY,ny);
      }
      const transfer = mode === 'move' && opts.clean && opts.shadow && Number.isInteger(dx) && Number.isInteger(dy);
      if (transfer && s.shadow === undefined) s.shadow = separateShadow(s);
      if (transfer && s.shadow) {
        moveShadow(s, out, dx, dy);
      } else {
        // Replace the old foreground with the prepared background.
        const pad=opts.clean?Math.min(3,Math.floor(Math.min(w,h)/110)):0;
        for (let yy = Math.max(0,t-pad); yy <= Math.min(h-1,bottom+pad); yy++)
          for (let xx = Math.max(0,l-pad); xx <= Math.min(w-1,right+pad); xx++) {
            const i = yy*w+xx;
            if (mask[i] || s.exterior[i]<=pad) for (let c=0;c<4;c++) out[4*i+c] = background[4*i+c];
          }
      }
      // Bilinear premultiplied foreground sampling and source-over compositing.
      for (let yy = Math.max(0,Math.floor(minY)); yy <= Math.min(h-1,Math.ceil(maxY)); yy++)
        for (let xx = Math.max(0,Math.floor(minX)); xx <= Math.min(w-1,Math.ceil(maxX)); xx++) {
          const sx = mode === 'rotate' ? cx+co*(xx-cx)+si*(yy-cy) : xx-dx;
          const sy = mode === 'rotate' ? cy-si*(xx-cx)+co*(yy-cy) : yy-dy;
          const ix = Math.floor(sx), iy = Math.floor(sy), fx = sx-ix, fy = sy-iy;
          let a=0, red=0, green=0, blue=0;
          for (let v=0;v<2;v++) for (let u=0;u<2;u++) {
            const px=ix+u, py=iy+v;
            if (px<0 || py<0 || px>=w || py>=h) continue;
            const i=py*w+px, p=4*i;
            const weight=(u?fx:1-fx)*(v?fy:1-fy)*mask[i]/255*src[p+3]/255;
            a+=weight; red+=weight*src[p]; green+=weight*src[p+1]; blue+=weight*src[p+2];
          }
          if (!a) continue;
          const p=4*(yy*w+xx), ba=out[p+3]/255*(1-a), oa=a+ba;
          out[p]=(red+out[p]*ba)/oa; out[p+1]=(green+out[p+1]*ba)/oa;
          out[p+2]=(blue+out[p+2]*ba)/oa; out[p+3]=255*oa;
        }
      return out;
    }
    // Local inverse warp. The displacement peaks at the destination handle.
    const hx = mode === 'rotate' ? cx : x+dx;
    const hy = mode === 'rotate' ? cy : y+dy;
    const left=Math.max(0,Math.floor(hx-r)), right=Math.min(w-1,Math.ceil(hx+r));
    const top=Math.max(0,Math.floor(hy-r)), bottom=Math.min(h-1,Math.ceil(hy+r));
    for (let yy=top;yy<=bottom;yy++) for (let xx=left;xx<=right;xx++) {
      const vx=xx-hx, vy=yy-hy, d=Math.sqrt(vx*vx+vy*vy);
      if (d>=r) continue;
      const i=yy*w+xx;
      if (mask && !mask[i]) continue;
      let f=1-smooth(d/r);
      if (mask) f *= Math.min(1, distance[i]/Math.max(1,r*0.15))*mask[i]/255;
      let sx, sy;
      if (mode === 'rotate') {
        const a=angle*(d<=Math.hypot(x-cx,y-cy)?1:1-smooth((d-Math.hypot(x-cx,y-cy))/Math.max(1,r-Math.hypot(x-cx,y-cy)))), c=Math.cos(a), sn=Math.sin(a);
        sx=cx+c*vx+sn*vy; sy=cy-sn*vx+c*vy;
      } else {
        sx=xx-dx*f; sy=yy-dy*f;
      }
      // Extend edge pixels when pulling the border of an opaque photo inward.
      sx = clamp(sx, 0, w - 1);
      sy = clamp(sy, 0, h - 1);
      const ix=Math.floor(sx), iy=Math.floor(sy), fx=sx-ix, fy=sy-iy;
      let a=0, red=0, green=0, blue=0;
      for (let v=0;v<2;v++) for (let u=0;u<2;u++) {
        const px=ix+u, py=iy+v;
        if (px<0 || py<0 || px>=w || py>=h) continue;
        const p=4*(py*w+px), weight=(u?fx:1-fx)*(v?fy:1-fy)*src[p+3]/255;
        a+=weight; red+=weight*src[p]; green+=weight*src[p+1]; blue+=weight*src[p+2];
      }
      const p=4*i;
      if (a) { out[p]=red/a; out[p+1]=green/a; out[p+2]=blue/a; }
      else { out[p]=0; out[p+1]=0; out[p+2]=0; }
      out[p+3]=255*a;
    }
    return out;
  }

  function suggest(s, options = {}) {
    const { x = 0, y = 0, dx = 0, dy = 0, mode = 'auto',
      pin = null, radius = 80, clean = false, shadow = false } = options;
    if (!['auto', 'move', 'rotate', 'bend'].includes(mode)) throw new RangeError('Unknown warp mode');
    const center = s.center;
    const pivot = pin || center;
    const u = pivot ? x - pivot.x : 0, v = pivot ? y - pivot.y : 0;
    const d = Math.hypot(u, v), drag = Math.hypot(dx, dy);
    const tangent = d && drag ? Math.abs(u * dy - v * dx) / (d * drag) : 0;
    const bounds = s.bounds;
    const edge = bounds && Math.hypot(u / Math.max(1, bounds[2] - bounds[0]),
      v / Math.max(1, bounds[3] - bounds[1])) > 0.27;
    let selected = mode;
    if (selected === 'auto') {
      if (pin && d > 4) selected = 'rotate';
      else if (!center || s.area > 0.55 * s.w * s.h) selected = 'bend';
      else selected = edge && tangent > 0.67 ? 'rotate' : 'move';
    }
    if (selected === 'move' && !center) selected = 'bend';
    let cx = pivot ? pivot.x : x, cy = pivot ? pivot.y : y;
    if (selected === 'rotate' && !pivot) {
      // An unselected region rotates around a nearby point within the brush.
      const offset = Math.max(1, radius * 0.5);
      cx = x - offset; cy = y;
      if (Math.abs(dy) < Math.abs(dx) * 0.25) {
        cx = x; cy = y + offset;
      }
    } else if (selected === 'rotate' && d < 1) {
      selected = center ? 'move' : 'bend';
    }
    const ux = x - cx, vy = y - cy;
    const angle = selected === 'rotate'
      ? Math.atan2(ux * dy - vy * dx, ux * (ux + dx) + vy * (vy + dy)) : 0;
    const brushRadius = selected === 'rotate' && !center ? Math.max(radius, 1.8 * Math.hypot(x - cx, y - cy)) : radius;
    return { mode: selected, x, y, dx, dy, cx, cy, angle, pin, radius: brushRadius, clean, shadow,
      connected: !!(clean && pin) };
  }

  function shiftedMask(s, opts = {}) {
    if (!s.mask) return null;
    const { w, h, mask } = s;
    const { mode = 'move', dx = 0, dy = 0, cx = 0, cy = 0, angle = 0 } = opts;
    if (mode === 'bend') return new Uint8Array(mask);
    if (!['move', 'rotate'].includes(mode)) throw new RangeError('Unknown warp mode');
    const out = new Uint8Array(w * h);
    const c = Math.cos(angle), sn = Math.sin(angle);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const sx = Math.round(mode === 'move' ? x - dx : cx + c * (x - cx) + sn * (y - cy));
      const sy = Math.round(mode === 'move' ? y - dy : cy - sn * (x - cx) + c * (y - cy));
      if (sx >= 0 && sy >= 0 && sx < w && sy < h) out[y * w + x] = mask[sy * w + sx];
    }
    return out;
  }
  return { prepare, render, suggest, shiftedMask };
});
