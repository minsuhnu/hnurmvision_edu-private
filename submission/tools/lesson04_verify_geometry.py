"""从当前 GLB 文件重算物点、坐标基和灯条网格，检查配置数据来源。"""
import hashlib,json,struct
from pathlib import Path
import numpy as np,yaml

ROOT=Path(__file__).resolve().parents[2]
class GLB:
    def __init__(self,path):
        data=path.read_bytes();magic,version,length=struct.unpack_from('<III',data)
        assert (magic,version,length)==(0x46546c67,2,len(data))
        self.sha256=hashlib.sha256(data).hexdigest();offset=12
        while offset<len(data):
            size,kind=struct.unpack_from('<II',data,offset);chunk=data[offset+8:offset+8+size]
            if kind==0x4e4f534a:self.doc=json.loads(chunk)
            elif kind==0x004e4942:self.binary=chunk
            offset+=8+size
        self.parents={c:i for i,n in enumerate(self.doc['nodes'])for c in n.get('children',[])};self.cache={}
    def world(self,node):
        if node in self.cache:return self.cache[node]
        n=self.doc['nodes'][node]
        if 'matrix'in n:m=np.array(n['matrix']).reshape(4,4,order='F')
        else:
            q=np.array(n.get('rotation',[0,0,0,1]),float);q/=np.linalg.norm(q);x,y,z,w=q
            m=np.eye(4);m[:3,:3]=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])@np.diag(n.get('scale',[1,1,1]));m[:3,3]=n.get('translation',[0,0,0])
        if node in self.parents:m=self.world(self.parents[node])@m
        self.cache[node]=m;return m
    def vertices(self,node):
        result=[]
        for primitive in self.doc['meshes'][self.doc['nodes'][node]['mesh']]['primitives']:
            a=self.doc['accessors'][primitive['attributes']['POSITION']]
            assert a['componentType']==5126 and a['type']=='VEC3' and 'sparse'not in a
            view=self.doc['bufferViews'][a['bufferView']];assert view.get('buffer',0)==0
            start=view.get('byteOffset',0)+a.get('byteOffset',0);stride=view.get('byteStride',12)
            for i in range(a['count']):result.append(struct.unpack_from('<fff',self.binary,start+stride*i))
        return np.array(result)
def transform(m,points):return (np.c_[points,np.ones(len(points))]@m.T)[:,:3]
def main():
    config=yaml.safe_load((ROOT/'configs/lesson04.yaml').read_text());meshes=json.loads((ROOT/'configs/lesson04_lamp_meshes.json').read_text());results=[]
    for ref in json.loads((ROOT/'configs/lesson04_geometry_sources.json').read_text()):
        asset=GLB(ROOT/'simulation/simulator/assets'/ref['asset']);model=config['models'][ref['size']]
        assert asset.sha256==ref['asset_sha256']==model['asset_sha256']
        center_inv=np.linalg.inv(asset.world(ref['CENTER_node']))
        marker=transform(center_inv@asset.world(ref['MARKER_node']),asset.vertices(ref['MARKER_node']));assert marker.shape==(4,3)
        centroid=marker.mean(0);_,_,vt=np.linalg.svd(marker-centroid);normal=vt[-1]
        x=marker[2]-marker[0];x-=normal*(x@normal);x/=np.linalg.norm(x)
        y=marker[1]-marker[0];y-=normal*(y@normal);y-=x*(y@x);y/=np.linalg.norm(y)
        basis=np.column_stack([x,y,np.cross(x,y)])
        lamps=[(transform(center_inv@asset.world(node),asset.vertices(node))-centroid)@basis for node in ref['lamp_nodes']]
        virtual=[]
        for points in lamps:
            lo=points.min(0);hi=points.max(0);mid=(lo+hi)/2
            virtual.extend([[mid[0],lo[1],mid[2]],[mid[0],hi[1],mid[2]]])
        virtual=np.array(virtual);z=virtual[:,2].mean();virtual[:,2]=0;virtual=virtual[[0,2,3,1]]
        point_error=float(np.max(np.abs(virtual-model['points_m'])))
        rotation_error=float(np.max(np.abs(basis-np.array(model['center_from_model_rotation']).reshape(3,3))))
        translation_error=float(np.max(np.abs(centroid+basis@np.array([0,0,z])-model['center_from_model_translation_m'])))
        mesh_error=0
        for original,stored in zip(lamps,meshes[ref['size']]):
            original=original-np.array([0,0,z]);stored=np.array(stored)
            distances=np.linalg.norm(original[:,None,:]-stored[None,:,:],axis=2)
            mesh_error=max(mesh_error,float(distances.min(0).max()),float(distances.min(1).max()))
        assert max(point_error,rotation_error,translation_error,mesh_error)<1e-10,'asset/model geometry mismatch'
        results.append({**ref,'virtual_points_max_error_m':point_error,'basis_max_error':rotation_error,
                        'center_translation_max_error_m':translation_error,'mesh_bidirectional_max_error_m':mesh_error})
    out=ROOT/'submission/lesson04_evidence/geometry_verification.json';out.write_text(json.dumps({'actual_GLB_recomputed':True,'models':results},indent=2));print(out)
if __name__=='__main__':main()
