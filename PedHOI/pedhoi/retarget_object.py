"""Joint object SE(3)/front-leg correction with interaction-mesh residuals.
The rear solution is fixed after collision-triggered ground-turn repairs.
"""
from pathlib import Path
import json,xml.etree.ElementTree as ET
import numpy as np,mujoco
from scipy.spatial.transform import Rotation as R,Slerp
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from .object_prior import corners
from .geometry import pair_distance,object_outward_normal
from .contact_repair import refine_grasp
from .phase_schedule import event_frames,source_frame_indices,smoothstep
from .stance import project_rear_rolling,repair_pickup_heading,repair_departure_heading

def run(cfg,out,seedpath):
 import sys
 sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments/resmimic_rolling_v2'))
 from build_reference import velocities,audit
 out=Path(out);z=dict(np.load(seedpath));prior=np.load(out/'interaction.npz');tt=z['time'];st=z['source_time'];half=np.array(cfg['box_dimensions_m'])/2;N=len(tt);nf=len(prior['source_clearance']);ts=np.arange(nf)/cfg['source_fps'];source_idx=source_frame_indices(st,cfg['source_fps'],nf)
 grasp,lift,land,release=event_frames(cfg['phase_detection'])
 tree=ET.parse(cfg['robot_xml']);root=tree.getroot();root.find('compiler').set('meshdir',str(Path(cfg['robot_xml']).parent/'assets'));body=ET.SubElement(root.find('worldbody'),'body',name='payload');ET.SubElement(body,'freejoint',name='payload_free');ET.SubElement(body,'geom',name='payload_box',type='box',size=' '.join(map(str,half)),mass=str(cfg['box_mass_kg']),rgba='.65 .36 .13 1',friction='.8 .02 .01',condim='6');tree.write(out/'scene.xml')
 m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m);obj=m.geom('payload_box').id;fi=np.array([0,1,2,4,5,6]);limits=m.jnt_range[1:17];q0=z['qpos'];baseR=R.from_quat(q0[:,[4,5,6,3]]);fw=baseR.apply(np.tile([0,0,-1.],(N,1)));yaw=np.unwrap(np.arctan2(fw[:,1],fw[:,0]));HR=R.from_euler('z',yaw)
 relative=R.from_quat(prior['source_object_relative_quat'][:,[1,2,3,0]]);fullR=HR[source_idx]*relative
 # Ground-rest pose has zero roll/pitch and is fixed in the world until lift/release.
 def upright(rot):mat=rot.as_matrix();return R.from_euler('z',np.arctan2(mat[1,0],mat[0,0]))
 firstR=upright(fullR[lift]);lastR=upright(fullR[land]);pnom=z['object_pos'][source_idx].copy()
 pnom[:lift,:2]=pnom[lift,:2];pnom[land:,:2]=pnom[land,:2]
 transition_s=.20
 gids=[];verts=[];wheelbodies=[]
 for leg in ['FL','FR']:
  b=m.body(leg+'_wheel_link').id;wheelbodies.append(b);g=np.where(m.geom_bodyid==b)[0][0];gids.append(g);mid=m.geom_dataid[g];verts.append(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]].copy())
 elbowids=[m.body('FL_calf').id,m.body('FR_calf').id];neckids=[m.body('FL_hip').id,m.body('FR_hip').id]
 target_corners=corners(half);limit=np.radians(cfg['object_rotation_limit_deg']);positionlimit=cfg['object_position_correction_limit_m'];qout=[];pout=[];rout=[];stats=[];prev=q0[0,7+fi].copy();prev_r=np.zeros(3);prev_delta=np.zeros(2)
 def evaluate(q,rot,pos,x):
  d.qpos[:23]=q;d.qpos[7+fi]=x;d.qpos[23:26]=pos;d.qpos[26:]=rot.as_quat()[[3,0,1,2]];mujoco.mj_forward(m,d)
  surface=[]
  for i,(g,v) in enumerate(zip(gids,verts)):
   w=v@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];local=(w-pos)@rot.as_matrix();center=(local.min(0)+local.max(0))/2;center[1]=local[:,1].min() if i==0 else local[:,1].max();surface.append(center)
  distances=[]
  for g in gids:
   distances.append(pair_distance(m,d,g,obj))
  boxpen=0.;selfpen=0.;floorpen=0.
  for c in d.contact:
   a,b=m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2]
   if obj in [c.geom1,c.geom2]:
    other=c.geom2 if c.geom1==obj else c.geom1
    if m.geom_bodyid[other] not in wheelbodies:boxpen=max(boxpen,-c.dist)
   elif a and b:selfpen=max(selfpen,-c.dist)
   elif a in wheelbodies or b in wheelbodies:floorpen=max(floorpen,-c.dist)
  nodes=np.vstack([d.qpos[:3],d.xpos[neckids].mean(0),d.xpos[elbowids],pos+rot.apply(surface)])
  localnodes=rot.inv().apply(nodes-pos);vertices=np.vstack([localnodes,target_corners])
  return np.array(surface),np.array(distances),np.array([boxpen,selfpen,floorpen]),vertices

 def select_rest_heading(k, nominal):
  """Find a nearby upright box heading with usable bilateral endpoint contact."""
  ix=source_idx[k];pose=q0[ix];p=np.r_[pnom[k,:2],half[2]]
  target=np.array([[-.09,half[1],half[2]+.04],[-.09,-half[1],half[2]+.04]])
  low,high=limits[fi,0]+1e-6,limits[fi,1]-1e-6
  seed=np.clip(pose[7+fi],low,high)
  yaw_error=(nominal.inv()*HR[ix]).as_rotvec()[2]
  best=None
  for fraction in (0.,.25,.5,.75,1.):
   angle=fraction*yaw_error
   rot=nominal*R.from_rotvec([0,0,angle])
   def residual(x):
    surface,dist,pen,_=evaluate(pose,rot,p,x)
    return np.r_[(surface-target).ravel()*.2,dist*5.,100*np.minimum(dist+1e-5,0),100*np.maximum(pen-1e-5,0)]
   fit=least_squares(residual,seed,bounds=(low,high),max_nfev=65)
   _,dist,pen,_=evaluate(pose,rot,p,fit.x)
   cosines=[]
   for i,g in enumerate(gids):
    normals,_=object_outward_normal(m,d,g,obj)
    cosines.append(max((rot.inv().apply(n)[1]*(1 if i==0 else -1) for n in normals),default=-1.))
   score=min(cosines)
   if score>.85 and np.abs(dist).max()<.002 and np.max(pen)<.001:
    return rot,dict(adjustment_deg=float(np.degrees(angle)),side_normal_cos_min=float(score))
   if best is None:
    best=dict(adjustment_deg=0.,side_normal_cos_min=float(score),feasible_candidate=False)
  return nominal,best

 firstR,pickup_heading=select_rest_heading(lift,firstR)
 lastR,placement_heading=select_rest_heading(land,lastR)
 print('rest box headings:',pickup_heading,placement_heading,flush=True)
 q0,approach=repair_pickup_heading(m,d,q0,z['axle_xy'],st,ts[grasp],ts[lift],np.r_[pnom[lift,:2],half[2]],firstR)
 q0,departure=repair_departure_heading(m,d,q0,z['axle_xy'],st,ts[land],ts[release],np.r_[pnom[land,:2],half[2]],lastR)
 if approach['applied'] or departure['applied']:
  fw=R.from_quat(q0[:,[4,5,6,3]]).apply([0,0,-1])
  yaw=np.unwrap(np.arctan2(fw[:,1],fw[:,0]));HR=R.from_euler('z',yaw);fullR=HR[source_idx]*relative
  z['yaw_rate']=np.gradient(yaw,tt)
 print('ground approach:',approach,flush=True)
 print('ground departure:',departure,flush=True)
 # Fit rolling contact after both heading repairs, before front-leg and box IK.
 rm=mujoco.MjModel.from_xml_path(cfg['robot_xml'])
 q0,rolling_projection=project_rear_rolling(rm,q0,cfg['output_fps'])
 print('rear rolling projection:',rolling_projection,flush=True)
 for k,ix in enumerate(source_idx):
  q=q0[ix].copy();active=lift<k<land;gap=float(z['jaw_gap'][ix]);withdraw=max(float(z['contact_targets'][ix,0,2]-z['object_pos'][ix,2]-half[2]-.04),0)
  target=np.array([[-.09,half[1]+gap,half[2]+.04+withdraw],[-.09,-half[1]-gap,half[2]+.04+withdraw]])
  wanted=relative[k].as_rotvec();wanted*=min(1,limit/max(np.linalg.norm(wanted),1e-9));initial=np.r_[prev,wanted if k==lift+1 else prev_r,prev_delta] if active else prev
  low=np.r_[limits[fi,0]+1e-6,np.full(3,-limit),np.full(2,-positionlimit)] if active else limits[fi,0]+1e-6;high=np.r_[limits[fi,1]-1e-6,np.full(3,limit),np.full(2,positionlimit)] if active else limits[fi,1]-1e-6
  def unpack(x):
   if active:
    weight=smoothstep(min(ts[k]-ts[lift],ts[land]-ts[k])/transition_s)
    rest=firstR if k-lift < land-k else lastR
    if weight==1:
     rot=HR[ix]*R.from_rotvec(x[6:9])
    else:
     target_rot=HR[ix]*R.from_rotvec(x[6:9])
     rot=rest*R.from_rotvec(weight*(rest.inv()*target_rot).as_rotvec())
   else:
    rot=firstR if k<=lift else lastR
   p=pnom[k].copy()
   if active:p[:2]+=weight*HR[ix].apply([*x[9:11],0])[:2]
   p[2]=np.abs(rot.as_matrix()[2])@half+cfg['clearance_scale']*prior['source_clearance'][k]
   return rot,p
  def fun(x):
   rot,p=unpack(x);surface,dist,pen,vertices=evaluate(q,rot,p,x[:6]);contact_on=float(z['grip_blend'][ix]);lap=prior['laplacian'][k]@vertices-prior['target_laplacian'][k]
   residual=[(surface-target).ravel(),dist*5*contact_on,100*np.minimum(dist+1e-5,0),100*np.maximum(pen-1e-5,0),cfg['laplacian_weight']*lap.ravel(),.001*(x[:6]-prev)]
   if active:residual.extend([.04*(rot.inv()*fullR[k]).as_rotvec(),.8*x[9:11],.008*(x[6:9]-prev_r),[max(np.linalg.norm(x[6:9])-limit,0)]])
   return np.concatenate(residual)
  fit=least_squares(fun,np.clip(initial,low+1e-8,high-1e-8),bounds=(low,high),max_nfev=65,ftol=1e-9,xtol=1e-9,gtol=1e-8)
  rot,p=unpack(fit.x);surface,dist,pen,vertices=evaluate(q,rot,p,fit.x[:6]);q=d.qpos[:23].copy();prev=fit.x[:6].copy()
  if active:prev_r=fit.x[6:9].copy();prev_delta=fit.x[9:11].copy()
  qout.append(q);pout.append(p);rout.append(rot.as_quat());stats.append([float(fit.cost),*dist,*pen,np.degrees((rot.inv()*fullR[k]).magnitude())])
  if k%40==0:print('object solve',k,'gap',dist,'penetration',pen,'rotation error deg',stats[-1][-1],flush=True)
 qout=np.array(qout);pout=np.array(pout);rotations=R.from_quat(rout);q=q0.copy();q[:,7+fi]=PchipInterpolator(ts,qout[:,7+fi])(st);dense_rot=Slerp(ts,rotations)(st);pos=PchipInterpolator(ts,pout)(st)
 # Correct interpolated z with exact oriented support; every frame has correct clearance.
 clearance=PchipInterpolator(ts,prior['source_clearance'])(st)*cfg['clearance_scale'];pos[:,2]=np.abs(dense_rot.as_matrix()[:,2,:])@half+clearance
 # Dense front-only cleanup. Object trajectory stays fixed; rear wheels remain untouched.
 errors=[];prev=q[0,7+fi].copy()
 for k in range(N):
  rot=dense_rot[k];p=pos[k];contact_on=z['grip_blend'][k];gap=z['jaw_gap'][k];withdraw=max(z['contact_targets'][k,0,2]-z['object_pos'][k,2]-half[2]-.04,0);target=np.array([[-.09,half[1]+gap,half[2]+.04+withdraw],[-.09,-half[1]-gap,half[2]+.04+withdraw]])
  def fun(x):
   surface,dist,pen,_=evaluate(q[k],rot,p,x);return np.r_[(surface-target).ravel()*.2,dist*5*contact_on,100*np.minimum(dist+1e-5,0),100*np.maximum(pen-1e-5,0),.0005*(x-prev)]
  fit=least_squares(fun,q[k,7+fi],bounds=(limits[fi,0]+1e-6,limits[fi,1]-1e-6),max_nfev=25,ftol=1e-9,gtol=1e-8,xtol=1e-9);prev=fit.x;surface,dist,pen,_=evaluate(q[k],rot,p,prev);q[k,7+fi]=prev;errors.append([*dist,*pen])
  if k%800==0:print('dense contacts',k,'gap',dist,'penetration',pen,flush=True)
 # Refine failed contact windows, then recover feasible motion toward the pose prior.
 contact=(st>=ts[lift])&(st<=ts[land])
 full_dense=HR*Slerp(ts,relative)(st);baselineR=R.from_quat(z['object_quat'][:,[1,2,3,0]])
 before_q,before_pos,before_rot=q,pos,dense_rot
 q,pos,dense_rot,side_repair,contact_refinement=refine_grasp(
  m,d,gids,obj,q,pos,dense_rot,HR,full_dense,baselineR,clearance,half,
  PchipInterpolator(ts,pnom[:,:2])(st),positionlimit,tt,contact,7+fi,
  (limits[fi,0]+1e-6,limits[fi,1]-1e-6),limit,
 )
 changed=(q!=before_q).any(axis=1)|(pos!=before_pos).any(axis=1)
 changed|=(dense_rot.as_quat()!=before_rot.as_quat()).any(axis=1)
 for k in np.flatnonzero(changed):
  _,dist,pen,_=evaluate(q[k],dense_rot[k],pos[k],q[k,7+fi]);errors[k]=[*dist,*pen]
 print('side normal repair:',side_repair,flush=True)
 print('contact and rotation refinement:',contact_refinement,flush=True)
 # Robot and object velocities are derived from the final corrected trajectories.
 v=velocities(rm,q,1/cfg['output_fps']);a=np.gradient(v,1/cfg['output_fps'],axis=0)
 err_old=np.degrees((baselineR.inv()*full_dense).magnitude());err_new=np.degrees((dense_rot.inv()*full_dense).magnitude())
 z.update(qpos=q,qvel=v,qacc=a,root_pos=q[:,:3],root_rot=q[:,[4,5,6,3]],dof_pos=q[:,7:],object_pos=pos,object_quat=dense_rot.as_quat()[:,[3,0,1,2]],object_lin_vel=np.gradient(pos,1/cfg['output_fps'],axis=0),object_prior_quat=full_dense.as_quat()[:,[3,0,1,2]],object_clearance=clearance,wheel_metrics=audit(rm,q,cfg['output_fps']),object_half_size=half,object_mass=cfg['box_mass_kg'],training_ready=False,payload_manipulation_validated=False)
 # Old contact_targets are obsolete after object rotation; store the actual new semantic proxy targets.
 z['contact_targets']=np.array([pos[k]+dense_rot[k].apply(np.array([[-.09,half[1]+z['jaw_gap'][k],half[2]+.04],[-.09,-half[1]-z['jaw_gap'][k],half[2]+.04]])) for k in range(N)])
 np.savez(out/'reference.npz',**z);np.savez(out/'optimization.npz',source_qpos=qout,source_object_pos=pout,source_object_quat=rotations.as_quat()[:,[3,0,1,2]],source_stats=stats,dense_errors=errors,orientation_error_before_deg=err_old,orientation_error_after_deg=err_new)
 report=dict(method='object-frame interaction Laplacian + bilateral surface/gap + collision penalties + SE3 prior; independent hard validation required',full_rotation_prior=True,rotation_limit_deg=cfg['object_rotation_limit_deg'],rotation_error_before_carry_rms_deg=float(np.sqrt(np.mean(err_old[contact]**2))),rotation_error_after_carry_rms_deg=float(np.sqrt(np.mean(err_new[contact]**2))),rear_qpos_unchanged=bool(np.array_equal(q[:,15:],q0[:,15:])),root_unchanged=bool(np.array_equal(q[:,:7],q0[:,:7])),solver='scipy least_squares; not the original SQP solver',dynamics_validated=False)
 report['approach_heading_repair']=approach
 report['departure_heading_repair']=departure
 report['rear_rolling_projection']=rolling_projection
 report['side_normal_repair']=side_repair
 report['contact_and_rotation_refinement']=contact_refinement
 report['pickup_box_heading']=pickup_heading
 report['placement_box_heading']=placement_heading
 (out/'retarget_report.json').write_text(json.dumps(report,indent=2));return report
if __name__=='__main__':
 import sys
 c=json.loads(Path(sys.argv[1]).read_text());print(run(c,c['output'],'experiments/human_ground_clamp/reference.npz'))
