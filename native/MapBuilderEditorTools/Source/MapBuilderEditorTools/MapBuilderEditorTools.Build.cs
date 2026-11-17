using UnrealBuildTool;
public class MapBuilderEditorTools : ModuleRules
{
    public MapBuilderEditorTools(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PublicDependencyModuleNames.AddRange(new string[] { "Core", "CoreUObject", "Engine" });
        PrivateDependencyModuleNames.AddRange(new string[] { "BlueprintGraph", "KismetCompiler", "AssetTools", "MeshUtilities", "UnrealEd", "MeshDescription", "StaticMeshDescription" });
    }
}
