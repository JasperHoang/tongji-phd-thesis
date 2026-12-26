from types import SimpleNamespace
import unittest
import numpy as np
import shapely
from shapely.geometry import Polygon
from wet_geometry import numeric_measures


class MeasuresTest(unittest.TestCase):
    def compare(self, ring, centers, hx=1., hy=.5):
        p=Polygon(ring)
        self.assertTrue(p.is_valid)
        a,f=numeric_measures(ring,centers,hx,hy)
        x,y=centers.T
        cells=shapely.box(x-hx/2,y-hy/2,x+hx/2,y+hy/2)
        expected=shapely.area(shapely.intersection(cells,p))/(hx*hy)
        offsets=np.array([[[-hx/2,-hy/2],[-hx/2,hy/2]],[[hx/2,-hy/2],[hx/2,hy/2]],
                          [[-hx/2,-hy/2],[hx/2,-hy/2]],[[-hx/2,hy/2],[hx/2,hy/2]]])
        lines=shapely.linestrings(centers[:,None,None,:]+offsets[None])
        ef=shapely.length(shapely.intersection(lines,p))/np.array([hy,hy,hx,hx])
        np.testing.assert_allclose(a,expected,rtol=0,atol=1.e-11)
        np.testing.assert_allclose(f,ef,rtol=0,atol=1.e-11)
        return a,f

    def test_concave_disconnected_rectangle_intersection(self):
        ring=np.array([[-2.,-2.],[2.,-2.],[2.,2.],[1.,2.],[1.,-1.],[-1.,-1.],[-1.,2.],[-2.,2.]])
        centers=np.stack(np.meshgrid(np.arange(-2.,2.1,.5),np.arange(-2.,2.1,.25)),-1).reshape(-1,2)
        self.compare(ring,centers)

    def test_exactly_coincident_boundary_and_shared_faces(self):
        ring=np.array([[-.5,-.25],[1.5,-.25],[1.5,0.],[-.5,0.]])
        a,f=self.compare(ring,np.array([[0.,0.],[1.,0.]]))
        np.testing.assert_array_equal(a,[.5,.5])
        self.assertEqual(f[0,1],f[1,0])
        self.assertEqual(f[0,2],1.)

    def test_thin_slivers_translated_and_reversed(self):
        for eps in [1.e-9,1.e-6,.01]:
            ring=np.array([[-.5,0.],[.5,eps],[.5,2*eps],[-.5,eps]])+np.array([40.,-12.])
            self.compare(ring,np.array([[40.,-12.],[41.,-12.]]))
            self.compare(ring[::-1],np.array([[40.,-12.],[41.,-12.]]))

    def test_random_simple_star_polygons_and_area_conservation(self):
        rng=np.random.default_rng(32028)
        centers=np.stack(np.meshgrid(np.arange(-4.,4.1),np.arange(-4.,4.1,.5)),-1).reshape(-1,2)
        for _ in range(20):
            theta=np.arange(30)*2*np.pi/30
            rad=rng.uniform(.5,3.,len(theta))
            ring=np.c_[rad*np.cos(theta),rad*np.sin(theta)]
            a,_=self.compare(ring,centers)
            self.assertAlmostEqual(a.sum()*.5,Polygon(ring).area,places=10)


if __name__=='__main__':unittest.main()
