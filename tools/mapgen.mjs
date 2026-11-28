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
const projNoClip = geoMercator().center(cfg.center).scale(cfg.scale).translate([W/2,H/2]);
const pathNoClip = geoPath(projNoClip);
const [x0,y0,x1,y1] = cfg.bbox;
let C = topo.feature(ctr, ctr.objects.countries).features.filter(f=>{const [x,y]=geoCentroid(f);return x>x0&&x<x1&&y>y0&&y<y1&&f.properties.name!=='Russia';});
const RU = topo.feature(ctr, ctr.objects.countries).features.find(f=>f.properties.name==='Russia');
if (RU && RU.geometry.type==='MultiPolygon') {   // keep only Russia's western polygons (the eastern ones wrap the antimeridian and flood the map)
  const polys = RU.geometry.coordinates.filter(p=>{const xs=p[0].map(c=>c[0]);return Math.max(...xs)<120 && Math.min(...xs)>-10;});
  C = C.concat([{type:'Feature',properties:{name:'Russia-west'},geometry:{type:'MultiPolygon',coordinates:polys}}]);
}
const r = n=>Math.round(n*10)/10;
const simp = d=>(d||'').replace(/(\d+\.\d+)/g, m=>String(r(+m)));
const pts = {}; for (const [k,[lon,lat]] of Object.entries(cfg.points)) pts[k] = proj([lon,lat]).map(r);
fs.writeFileSync(process.argv[3], JSON.stringify({land: simp(pathNoClip(topo.feature(lnd, lnd.objects.land))), coast: simp(path(topo.feature(lnd, lnd.objects.land))), pts}));
console.log(Object.keys(pts).map(k=>k+':'+pts[k]).join('  '));
