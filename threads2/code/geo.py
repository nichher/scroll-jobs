"""mesh -> 9.6 um voxels of the 2.4 um scan, angle about the axis, continuous turn number"""
import numpy as np,json,os,tifffile
D=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/data/'
M=np.array(json.load(open(D+'t.json'))['transformation_matrix'],float);M=np.vstack([M[:3],[0,0,0,1]]) if M.shape[0]==3 else M
Mi=np.linalg.inv(M)
U=np.array(sorted([c['z'],c['x'],c['y']] for c in json.load(open(D+'umb.json'))['control_points']),float)/4
def seg(n):
    d=D+'seg/'+n+'/';p=[tifffile.imread(d+a+'.tif').astype('f4') for a in 'xyz'];bad=(p[0]==-1)&(p[1]==-1)|(p[2]<-1e5)
    q=[(Mi[i,0]*p[0]+Mi[i,1]*p[1]+Mi[i,2]*p[2]+Mi[i,3])/4 for i in range(3)]
    for a in q:a[bad]=np.nan
    return q   # x,y,z
def angle(x,y,z):
    return np.arctan2(y-np.interp(z,U[:,0],U[:,2]),x-np.interp(z,U[:,0],U[:,1])),np.hypot(y-np.interp(z,U[:,0],U[:,2]),x-np.interp(z,U[:,0],U[:,1]))
