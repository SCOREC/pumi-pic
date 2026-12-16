#include "tracing/geometry.hpp"
#include <pumipic_adjacency.hpp>
#include <team_policy.hpp>
#include <cstdio>
#include <stdexcept>
namespace p=pumipic;
namespace t=tracing_test;
using Fields=p::MemberTypes<p::Vector3d,p::Vector3d,int>;
using PS=p::ParticleStructure<Fields>;

std::unique_ptr<PS> particles(const std::string& backend,int ne,int seed) {
  PS::kkLidView ppe("tracing/ppe",ne);PS::kkGidView gids("tracing/gids",ne);
  o::parallel_for(ne,OMEGA_H_LAMBDA(int cell){ppe(cell)=cell==seed;gids(cell)=cell;});
  auto policy=p::TeamPolicyAuto(ne,32);
  if(backend=="csr")return std::unique_ptr<PS>(new p::CSR<Fields>(policy,ne,1,ppe,gids));
  if(backend=="scs")return std::unique_ptr<PS>(new p::SellCSigma<Fields>(policy,1024,1,ne,1,ppe,gids));
#ifdef PP_ENABLE_CAB
  if(backend=="dps")return std::unique_ptr<PS>(new p::DPS<Fields>(policy,ne,1,ppe,gids));
#endif
  throw std::invalid_argument("unknown particle backend");
}
t::Result trace(o::Mesh& mesh,const t::Flight& flight,const std::string& backend) {
  const int seed=t::starting_cell(o::HostRead<int>(mesh.ask_elem_verts()),mesh.dim(),flight);
  PS_ALWAYS_ASSERT(seed>=0);
  auto ps=particles(backend,mesh.nelems(),seed);
  auto origin=ps->get<0>(),target=ps->get<1>();auto ids=ps->get<2>();
  const auto a=o::vector_3(flight.origin[0],flight.origin[1],flight.origin[2]);
  const auto b=o::vector_3(flight.target[0],flight.target[1],flight.target[2]);o::Write<int> slot(1,-1);
  auto initialize=PS_LAMBDA(int,int pid,bool mask){if(mask){slot[0]=pid;ids(pid)=20359;
    for(int d=0;d<3;++d){origin(pid,d)=a[d];target(pid,d)=b[d];}}};
  p::parallel_for(ps.get(),initialize,"tracing_initialize");
  const int native=o::HostRead<int>(slot)[0];PS_ALWAYS_ASSERT(native>=0);
  o::Write<int> elements,faces;o::Write<double> points;
  t::Result result;
  result.found=p::search_mesh(mesh,ps.get(),origin,target,ids,elements,true,faces,points,384,0);
  o::Write<double> positions(6);o::Write<int> active(1,0);
  auto gather=PS_LAMBDA(int,int pid,bool mask){if(mask){Kokkos::atomic_inc(&active[0]);
    for(int d=0;d<3;++d){positions[d]=origin(pid,d);positions[d+3]=target(pid,d);}}};
  p::parallel_for(ps.get(),gather,"tracing_check_storage");
  const o::HostRead<double> host(positions);const o::HostRead<int> parents(elements),hits(faces);
  result.active=o::HostRead<int>(active)[0];result.parent=parents[native];result.face=hits.size()>native?hits[native]:-1;
  for(int d=0;d<3;++d){result.origin[d]=host[d];result.target[d]=host[d+3];}
  if(points.size()>=(native+1)*mesh.dim()){
    const o::HostRead<double> x(points);for(int d=0;d<mesh.dim();++d)result.point[d]=x[mesh.dim()*native+d];
  }
  return result;
}
int main(int argc,char** argv) {
  o::Library lib(&argc,&argv);
  if(argc<3||lib.world()->size()!=1)return 2;
  const std::string data=argv[1],backend=argv[2],selection=argc>3?argv[3]:"passing";
  if(selection!="passing"&&selection!="known"&&selection!="all")return 2;
  const auto meshes=t::mesh_fixtures();const auto flights=t::flights();
  int queries=0,failures=0,loaded=-1;std::unique_ptr<o::Mesh> mesh;
  for(const auto& flight:flights){
    if(selection!="all"&&flight.known_failure!=(selection=="known"))continue;
    if(loaded!=flight.mesh){mesh.reset(new o::Mesh(t::make_mesh(lib,meshes[flight.mesh],data)));loaded=flight.mesh;}
    const auto result=trace(*mesh,flight,backend);++queries;
    if(!t::check(*mesh,flight,result)){
      ++failures;std::printf("TRACING_FAIL %s parent=%d face=%d found=%d\n",flight.name,result.parent,result.face,result.found);
    }
  }
  std::printf("TRACING_RESULT backend=%s selection=%s queries=%d failures=%d\n",backend.c_str(),selection.c_str(),queries,failures);
  return failures?1:0;
}
