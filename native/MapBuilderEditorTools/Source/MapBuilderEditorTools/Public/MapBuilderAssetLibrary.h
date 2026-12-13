// Unreal editor operations for map assets and Blueprints.
#pragma once
#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "MapBuilderAssetLibrary.generated.h"

class UStaticMesh;
class UMeshComponent;

UCLASS()
class MAPBUILDEREDITORTOOLS_API UMapBuilderAssetLibrary : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()
public:
    UFUNCTION(BlueprintCallable, Category="Map Generation|Editor")
    static bool ConfigureBlueprintOverlapCallbacks(UObject* BlueprintAsset, FName TriggerComponent, FName ReceiverGetter, FName BeginFunction, FName EndFunction);

    UFUNCTION(BlueprintCallable, Category="Map Generation|Editor")
    static bool CopyAssetPackages(const TMap<FString, FString>& SourceToDestination);

    UFUNCTION(BlueprintCallable, Category="Map Generation|Editor")
    static bool RepeatStaticMesh(UStaticMesh* Source, UStaticMesh* Destination, const TArray<FTransform>& Copies);

    UFUNCTION(BlueprintCallable, Category="Map Generation|Editor")
    static UStaticMesh* BakeMeshComponents(const TArray<UMeshComponent*>& Components, const FTransform& RootTransform, const FString& PackageName);

    UFUNCTION(BlueprintCallable, Category="Map Generation|Editor")
    static bool CopySimpleCollision(UStaticMesh* Source, UStaticMesh* Destination);
};
