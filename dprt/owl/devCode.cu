#include "owl/owl_device.h"
#include "OWLBackend.h"

using namespace dprt::owl;

extern "C" __constant__ LaunchParams optixLaunchParams;


#if EXP_DOUBLE_DISTANCE
# include "devCode-doubleDistance.cu"
#elif EXP_DOUBLE_TRITEST
# include "devCode-doubleTriTest.cu"
#else

/*! DEFAULT ch prog */
OPTIX_CLOSEST_HIT_PROGRAM(TriMesh)()
{
  auto &geom = owl::getProgramData<dprt::owl::TriangleMesh::DD>();
  DPRTHit hit;
  hit.primID = optixGetPrimitiveIndex();
  hit.instID = optixGetInstanceIndex();
  hit.geomUserData = geom.userData;
  hit.t = optixGetRayTmax();
  hit.u = optixGetTriangleBarycentrics().x;
  hit.v = optixGetTriangleBarycentrics().y;
  
  auto prd = owl::getPRD<DPRTHit *>();
  *prd = hit;
}

/*! DEFAULT any-hit prog; only enabled for dprtTrace_OpenMC(), where
    it decides which hits get accepted (see openMCAcceptHit()). The
    PRD's hit->t tracks the closest hit accepted so far (the closest
    hit program then overwrites the whole hit) */
OPTIX_ANY_HIT_PROGRAM(TriMesh)()
{
  auto &lp = optixLaunchParams;
  int rayID = owl::getLaunchIndex().x+1024*owl::getLaunchIndex().y;
  auto &geom = owl::getProgramData<dprt::owl::TriangleMesh::DD>();
  vec3i idx = geom.indices[optixGetPrimitiveIndex()];
  vec3f a = geom.vertices[idx.x];
  vec3f b = geom.vertices[idx.y];
  vec3f c = geom.vertices[idx.z];
  float3 dir = optixGetObjectRayDirection();
  bool fromFront = dot(cross(b-a,c-a),(const vec3f&)dir) < 0.f;
  DPRTHit *hit = owl::getPRD<DPRTHit *>();
  float t = optixGetRayTmax();
  if (!dprt::openMCAcceptHit(geom.userData,fromFront,
                             lp.rayMaterials[rayID],
                             (bool)lp.properlyEmbedded,
                             t,(float)hit->t)) {
    optixIgnoreIntersection();
    return;
  }
  hit->t = t;
}

OPTIX_RAYGEN_PROGRAM(raygen)()
{
  int rayID = owl::getLaunchIndex().x+1024*owl::getLaunchIndex().y;
  auto &lp = optixLaunchParams;
  if (rayID >= lp.numRays)
    return;
  
  // if (rayID == 512*1024+512) {
  //   printf("rayid %i\n",rayID);
  // }
  owl::Ray ray(owl::vec3f((owl::vec3d&)lp.rays[rayID].origin),
               owl::vec3f((owl::vec3d&)lp.rays[rayID].direction),
               lp.rays[rayID].tMin,
               lp.rays[rayID].tMax);
  DPRTHit *hit = &lp.hits[rayID];
  hit->primID = -1;
  // (any-hit only tracks the closest accepted hit, in hit->t)
  hit->t = ray.tmax;
  owl::traceRay(lp.model,ray,hit,
                lp.rayMaterials ? 0u : (uint32_t)OPTIX_RAY_FLAG_DISABLE_ANYHIT);
}


#endif
