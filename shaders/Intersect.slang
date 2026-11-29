// Intersect.slang
import Common;

[[vk::push_constant]]
ConstantBuffer<SceneParams> params;

// Descriptor Set 0 Bindings
[[vk::binding(0, 0)]] RaytracingAccelerationStructure g_TLAS;
[[vk::binding(2, 0)]] RWStructuredBuffer<RayPayload>  g_RayQueue;
[[vk::binding(3, 0)]] RWStructuredBuffer<HitPayload> g_HitQueue;
[[vk::binding(5, 0)]] Sampler2D g_Textures[];

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint2 pixelCoord = dispatchThreadID.xy;
    if (pixelCoord.x >= params.width || pixelCoord.y >= params.height)
        return;

    uint rayIndex = pixelCoord.y * params.width + pixelCoord.x;
    RayPayload ray = g_RayQueue[rayIndex];
    HitPayload hit = (HitPayload)0; // hitStatus = 0 defaults to Miss/Environment

    if (isRayTerminated(ray.bounceCount))
    {
        return;
    }

    // 1. Setup ray descriptor
    RayDesc rayDesc;
    rayDesc.Origin    = ray.origin;
    rayDesc.Direction = ray.direction;
    rayDesc.TMin      = ray.tMin;
    rayDesc.TMax      = ray.tMax;

    GpuMeshDesc *meshDescs = (GpuMeshDesc *)params.vertexBufferAddress;
    GpuOpenPbrMaterial *materials = (GpuOpenPbrMaterial *)params.materialBufferAddress;

    // 2. Hardware inline ray query traversal
    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(g_TLAS, RAY_FLAG_NONE, 0xFF, rayDesc);
    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            uint candInst = query.CandidateInstanceIndex();
            uint candPrim = query.CandidatePrimitiveIndex();
            float2 candBary = query.CandidateTriangleBarycentrics();

            if (passesAlphaCutout(candInst, candPrim, candBary, meshDescs, materials, g_Textures))
            {
                query.CommitNonOpaqueTriangleHit();
            }
        }
    }

    // 3. Populate Hit Queue on triangle intersection
    if (query.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
    {
        hit.hitStatus = 1;
        hit.instanceCustomIndex = query.CommittedInstanceIndex();
        hit.primitiveId = query.CommittedPrimitiveIndex();
        hit.worldPos = ray.origin + ray.direction * query.CommittedRayT();

        float3x4 objToWorld = query.CommittedObjectToWorld3x4();
        float3x3 worldMat = float3x3(
            objToWorld[0].xyz,
            objToWorld[1].xyz,
            objToWorld[2].xyz
        );

        GpuMeshDesc mesh = meshDescs[hit.instanceCustomIndex];

        uint *indices = (uint *)mesh.indexBufferAddress;
        uint3 tri = uint3(
            indices[hit.primitiveId * 3 + 0],
            indices[hit.primitiveId * 3 + 1],
            indices[hit.primitiveId * 3 + 2]
        );
        float3 *positions = (float3 *)mesh.positionBufferAddress;
        float3 localGeomNormal = cross(
            positions[tri.y] - positions[tri.x],
            positions[tri.z] - positions[tri.x]
        );
        float3 worldGeomNormal = normalize(mul(worldMat, localGeomNormal));

        VertexAttributes *attrs = (VertexAttributes *)mesh.attributtesBufferAddress;
        float2 bary = query.CommittedTriangleBarycentrics();
        float w0 = 1.0f - bary.x - bary.y;
        float w1 = bary.x;
        float w2 = bary.y;

        VertexAttributes a0 = attrs[tri.x];
        VertexAttributes a1 = attrs[tri.y];
        VertexAttributes a2 = attrs[tri.z];

        float3 localNormal = normalize(a0.norm * w0 + a1.norm * w1 + a2.norm * w2);
        hit.uv = a0.uv * w0 + a1.uv * w1 + a2.uv * w2;

        if (dot(localNormal, localNormal) < 1e-6f)
        {
            localNormal = localGeomNormal;
        }

        float3 worldShadingNormal = normalize(mul(worldMat, localNormal));

        // Ensure smooth shading normal agrees with the true polygon winding
        if (dot(worldShadingNormal, worldGeomNormal) < 0.0f)
        {
            worldShadingNormal = -worldShadingNormal;
        }

        // True front-face test using polygon winding, stored in hit.padding
        bool isFrontFace = (dot(worldGeomNormal, -ray.direction) >= 0.0f);
        hit.normal = isFrontFace ? worldShadingNormal : -worldShadingNormal;
        hit.padding = isFrontFace ? 1u : 0u;
    }

    g_HitQueue[rayIndex] = hit;
}
