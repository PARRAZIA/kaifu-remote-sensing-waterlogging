"""Meaningful invariants: near/far screening, missing data, terrain and outputs."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from rsapp.waterlogging import Options,classify_zones,terrain,run_screening


class ScreeningTests(unittest.TestCase):
    def test_two_paths_missing_water_and_exact_thresholds(self):
        shape=(8,8);valid=np.ones(shape,bool);known=valid.copy();known[0,0]=False
        labels=np.ones(shape,int);labels[5:,:]=2
        water=np.zeros(shape,bool);water[7,7]=True
        slope=np.ones(shape);tpi=np.zeros(shape);dist=np.full(shape,600.);dist[:,:4]=500
        tpi[1,1]=.5;slope[2,2]=2.01
        zones,levels,_,_=classify_zones(slope,tpi,dist,labels,water,valid,known,[1],[2],Options(min_patch_pixels=1))
        self.assertEqual(zones[0,0],6);self.assertEqual(zones[1,1],1)
        self.assertEqual(zones[2,2],1);self.assertEqual(zones[3,3],4)
        self.assertEqual(zones[3,5],3);self.assertEqual(zones[6,1],2)
        self.assertEqual(zones[7,7],5);self.assertEqual(levels[7,7],4)
        self.assertEqual(levels[3,5],2)

    def test_nodata_does_not_create_false_terrain(self):
        dem=np.full((31,31),50.);good=np.ones_like(dem,bool);good[14:17,14:17]=False
        dem[~good]=np.nan
        slope,tpi,reliable,size=terrain(dem,good,30,300)
        self.assertFalse(reliable[15,15]);self.assertAlmostEqual(tpi[10,10],0)
        self.assertTrue(np.all(slope[reliable]==0));self.assertEqual(size,11)

    def test_full_export_conservation_and_no_water_error(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);tf=from_origin(500000,3150000,30,30);shape=(35,35)
            profile=dict(driver='GTiff',height=35,width=35,count=1,crs='EPSG:32649',transform=tf)
            for name,a,nodata in [('dem',np.full(shape,50,np.float32),-9999),('classification',np.ones(shape,np.uint8),0),('water',np.zeros(shape,np.uint8),255)]:
                if name=='water':a[10:25,10:12]=1
                with rasterio.open(root/(name+'.tif'),'w',**profile,dtype=str(a.dtype),nodata=nodata) as ds:ds.write(a,1)
            g=dict(type='Polygon',coordinates=[[[500150,3149850],[500900,3149850],[500900,3149100],[500150,3149100],[500150,3149850]]])
            boundary=dict(type='FeatureCollection',features=[dict(type='Feature',properties={},geometry=transform_geom(profile['crs'],'EPSG:4326',g))])
            (root/'boundary.geojson').write_text(json.dumps(boundary))
            inputs={k:str(root/(k+'.tif')) for k in ['dem','classification','water']}
            inputs.update(boundary=str(root/'boundary.geojson'),classes=['Residential','Forest'])
            out=root/'out';result=run_screening(inputs,out,Options(water_min_area=0))
            meta=result['metadata']
            self.assertAlmostEqual(sum(r['面积平方公里'] for r in meta['zone_statistics']),meta['effective_area_km2'])
            self.assertAlmostEqual(sum(r['面积平方公里'] for r in meta['level_statistics']),meta['effective_area_km2'])
            self.assertTrue(meta['no_new_data']);self.assertEqual(len(meta['snapshots']),10)
            with rasterio.open(out/'管控建议分区.tif') as ds:
                a=ds.read(1);self.assertTrue(np.all(a[10:25,10:12]==5))
                self.assertEqual(ds.nodata,255)
            self.assertTrue((out/'管控建议分区.geojson').is_file())
            self.assertTrue((out/'管控分区统计.csv').read_bytes().startswith(b'\xef\xbb\xbf'))
            with rasterio.open(root/'water.tif','r+') as ds:ds.write(np.zeros(shape,np.uint8),1)
            with self.assertRaisesRegex(ValueError,'水体'):run_screening(inputs,root/'empty',Options(water_min_area=0))


if __name__=='__main__':unittest.main()
