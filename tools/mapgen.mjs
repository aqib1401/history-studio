// node mapgen2.mjs config.json out.json  -> land path + projected points for a route map
import fs from 'fs';
import * as topo from 'topojson-client';
import { geoMercator, geoPath, geoCentroid } from 'd3-geo';
const cfg = JSON.parse(fs.readFileSync(process.argv[2]));
const ctr = JSON.parse(fs.readFileSync('./node_modules/world-atlas/countries-50m.json'));
const lnd = JSON.parse(fs.readFileSync('./node_modules/world-atlas/land-50m.json'));
const W=1920,H=1080;
const proj = geoMercator().center(cfg.center).scale(cfg.scale).translate([W/2,H/2]).clipExtent([[-60,-60],[W+60,H+60]]);
const path = geoPath(proj);
const [x0,y0,x1,y1] = cfg.bbox;
const C = topo.feature(ctr, ctr.objects.countries).features.filter(f=>{const [x,y]=geoCentroid(f);return x>x0&&x<x1&&y>y0&&y<y1&&f.properties.name!=='Russia';});
const r = n=>Math.round(n*10)/10;
const simp = d=>(d||'').replace(/(\d+\.\d+)/g, m=>String(r(+m)));
const pts = {}; for (const [k,[lon,lat]] of Object.entries(cfg.points)) pts[k] = proj([lon,lat]).map(r);
fs.writeFileSync(process.argv[3], JSON.stringify({land: C.map(f=>simp(path(f))).join(''), coast: simp(path(topo.feature(lnd, lnd.objects.land))), pts}));
console.log(Object.keys(pts).map(k=>k+':'+pts[k]).join('  '));
