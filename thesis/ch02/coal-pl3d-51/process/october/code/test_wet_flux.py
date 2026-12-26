from types import SimpleNamespace
import unittest
import numpy as np
from wet_flux_v16.wet_flux import matrix,measures


class Tests(unittest.TestCase):
    def test_partial_face_conductance_and_conservation(self):
        neighbors=np.array([[0,1,0,0],[0,1,1,1]])
        ids=np.array([0,1]);local=neighbors.copy();mask=np.ones(2)
        frac=np.array([.25,1.]);width=np.array([.25,1.])*1.e-3
        faces=np.zeros((2,4));faces[0,1]=faces[1,0]=.5
        A=matrix(width,ids,.36,neighbors,1.,.5,mask,local,frac,faces).toarray()[:,:2]
        coefficient=.5*(1.e-3)**3/.36
        np.testing.assert_allclose(A,np.array([[-1,1],[1,-1]])*coefficient,rtol=1e-15,atol=0.)
        np.testing.assert_allclose(A.sum(axis=0),0.,atol=1e-25)

    def test_actual_polygon_gives_shared_wet_face_and_area(self):
        mesh=SimpleNamespace(NumberOfElts=2,hx=1.,hy=1.,CenterCoor=np.array([[0.,0.],[1.,0.]]))
        points=np.array([[-.5,-.5],[1.5,-.5],[1.5,0.],[-.5,0.],[-.5,-.5]])
        front=np.c_[points[:-1],points[1:]]
        frac,faces=measures(front,mesh,np.array([0,1]))
        np.testing.assert_array_equal(frac,[.5,.5])
        self.assertEqual(faces[0,1],.5);self.assertEqual(faces[1,0],.5)


if __name__=='__main__':unittest.main()
