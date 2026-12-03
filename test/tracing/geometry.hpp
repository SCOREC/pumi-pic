#ifndef PUMIPIC_TEST_TRACING_GEOMETRY_HPP
#define PUMIPIC_TEST_TRACING_GEOMETRY_HPP
#include "fixtures.hpp"
#include <Omega_h_build.hpp>
#include <Omega_h_file.hpp>
#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
namespace tracing_test {
namespace o=Omega_h;
inline o::Mesh make_mesh(o::Library& lib,const MeshFixture& f,const std::string& data) {
  if(f.file)return o::read_mesh_file(data+"/"+f.file,lib.self());
  if(f.subdivisions)return o::build_box(lib.self(),OMEGA_H_SIMPLEX,1,1,f.dim==3?1:0,
      f.subdivisions,f.subdivisions,f.dim==3?f.subdivisions:0);
  o::HostWrite<double> xyz(f.coordinates.size());o::HostWrite<int> cells(f.cells.size());
  for(int i=0;i<xyz.size();++i)xyz[i]=f.coordinates[i];
  for(int i=0;i<cells.size();++i)cells[i]=f.cells[i];
  o::Mesh mesh(&lib);mesh.set_comm(lib.self());
  o::build_from_elems_and_coords(&mesh,OMEGA_H_SIMPLEX,f.dim,o::Write<int>(cells),o::Write<double>(xyz));
  return mesh;
}
inline Vertices vertex_set(const o::HostRead<int>& cells,int dim,int cell) {
  Vertices result{{-1,-1,-1,-1}};
  for(int v=0;v<=dim;++v)result[v]=cells[(dim+1)*cell+v];
  std::sort(result.begin(),result.begin()+dim+1);return result;
}
inline int starting_cell(const o::HostRead<int>& cells,int dim,const Flight& f) {
  for(int cell=0;cell<cells.size()/(dim+1);++cell)if(vertex_set(cells,dim,cell)==f.seed)return cell;
  return -1;
}
using Point=std::array<double,3>;
inline long double distance2(const Point& a,const Point& b,int dim) {
  long double value=0;for(int d=0;d<dim;++d){const long double delta=static_cast<long double>(a[d])-b[d];value+=delta*delta;}return value;
}
// Independent finite-facet distance in long double: cross products avoid the
// subtraction of nearly equal squared lengths in a thin triangle's Gram matrix.
using Wide=std::array<long double,3>;
inline Wide minus(const Wide& a,const Wide& b){return {{a[0]-b[0],a[1]-b[1],a[2]-b[2]}};}
inline long double dot(const Wide& a,const Wide& b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
inline Wide cross(const Wide& a,const Wide& b){return {{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
inline long double segment_distance(const Wide& p,const Wide& a,const Wide& b){
  const auto u=minus(b,a),v=minus(p,a);const auto uu=dot(u,u);
  const auto t=uu>0?std::max(0.L,std::min(1.L,dot(u,v)/uu)):0.L;
  Wide r;for(int d=0;d<3;++d)r[d]=v[d]-t*u[d];return dot(r,r);
}
inline long double facet_distance(const o::HostRead<double>& xyz,const o::HostRead<int>& faces,
    int dim,int face,const Point& point){
  Wide p{{point[0],point[1],point[2]}},v[3]{};
  for(int k=0;k<dim;++k)for(int d=0;d<dim;++d)v[k][d]=xyz[dim*faces[dim*face+k]+d];
  if(dim==2)return segment_distance(p,v[0],v[1]);
  const auto normal=cross(minus(v[1],v[0]),minus(v[2],v[0]));const auto nn=dot(normal,normal);
  const auto offset=dot(normal,minus(p,v[0]));bool inside=nn>0;
  for(int k=0;k<3;++k)inside&=dot(normal,cross(minus(v[(k+1)%3],v[k]),minus(p,v[k])))>=0;
  if(inside)return offset*offset/nn;
  return std::min(segment_distance(p,v[0],v[1]),std::min(segment_distance(p,v[1],v[2]),segment_distance(p,v[2],v[0])));
}
struct Result {bool found=false;int parent=-2,face=-1,active=0;Point origin{},target{},point{};};
inline bool check(o::Mesh& mesh,const Flight& f,const Result& r) {
  const int dim=mesh.dim();const auto bound=static_cast<long double>(f.allowance)*f.allowance;
  if(!r.found||r.active!=1||r.origin!=f.origin||r.target!=f.target)return false;
  if(r.face>=0||r.parent==-1){
    if(r.face<0||r.face>=mesh.nents(dim-1)||distance2(r.point,f.exit_point,dim)>bound)return false;
    return facet_distance(o::HostRead<double>(mesh.coords()),o::HostRead<int>(mesh.ask_verts_of(dim-1)),dim,r.face,r.point)<=bound;
  }
  if(f.exits||r.parent<0||r.parent>=mesh.nelems())return false;
  const auto vertices=vertex_set(o::HostRead<int>(mesh.ask_elem_verts()),dim,r.parent);
  return std::find(f.destinations.begin(),f.destinations.end(),vertices)!=f.destinations.end();
}
} // namespace tracing_test
#endif
