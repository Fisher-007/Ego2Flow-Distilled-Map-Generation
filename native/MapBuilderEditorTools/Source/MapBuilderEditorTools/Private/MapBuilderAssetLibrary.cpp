#include "MapBuilderAssetLibrary.h"
#include "UObject/UnrealType.h"
#include "Engine/Blueprint.h"
#include "EdGraphSchema_K2.h"
#include "K2Node_CallFunction.h"
#include "K2Node_ComponentBoundEvent.h"
#include "Kismet2/BlueprintEditorUtils.h"
#include "Kismet2/KismetEditorUtilities.h"
#include "AssetToolsModule.h"
#include "IAssetTools.h"
#include "Modules/ModuleManager.h"
#include "Engine/StaticMesh.h"
#include "StaticMeshAttributes.h"
#include "StaticMeshOperations.h"

bool UMapBuilderAssetLibrary::CopyAssetPackages(const TMap<FString, FString>& SourceToDestination)
{
    return FModuleManager::LoadModuleChecked<FAssetToolsModule>("AssetTools")
        .Get().AdvancedCopyPackages(SourceToDestination, true, true);
}

bool UMapBuilderAssetLibrary::RepeatStaticMesh(UStaticMesh* Source, UStaticMesh* Destination, const TArray<FTransform>& Copies)
{
    if (!Source || !Destination || Source == Destination || Copies.Num() == 0)
    {
        return false;
    }
    const FMeshDescription* Original = Source->GetMeshDescription(0);
    if (!Original)
    {
        return false;
    }
    FMeshDescription Repeated;
    FStaticMeshAttributes Attributes(Repeated);
    Attributes.Register();
    for (const FTransform& Transform : Copies)
    {
        FStaticMeshOperations::FAppendSettings Settings;
        Settings.MeshTransform = Transform;
        for (int32 Channel = 0; Channel < FStaticMeshOperations::FAppendSettings::MAX_NUM_UV_CHANNELS; ++Channel)
        {
            Settings.bMergeUVChannels[Channel] = true;
        }
        FStaticMeshOperations::AppendMeshDescription(*Original, Repeated, Settings);
    }
    const int32 ExpectedVertices = Original->Vertices().Num() * Copies.Num();
    if (Repeated.Vertices().Num() != ExpectedVertices)
    {
        return false;
    }
    Destination->Modify();
    Destination->SetNumSourceModels(1);
    Destination->GetSourceModel(0).BuildSettings = Source->GetSourceModel(0).BuildSettings;
    Destination->StaticMaterials = Source->StaticMaterials;
    Destination->CreateMeshDescription(0, MoveTemp(Repeated));
    Destination->CommitMeshDescription(0);
    Destination->Build(false);
    Destination->PostEditChange();
    Destination->MarkPackageDirty();
    UE_LOG(LogTemp, Display, TEXT("Map Generation repeated mesh %s: %d copies, %d vertices, %d material slots"),
        *Destination->GetPathName(), Copies.Num(), ExpectedVertices, Destination->StaticMaterials.Num());
    return true;
}

#include "MeshUtilities.h"
#include "Components/MeshComponent.h"

UStaticMesh* UMapBuilderAssetLibrary::BakeMeshComponents(const TArray<UMeshComponent*>& Components, const FTransform& RootTransform, const FString& PackageName)
{
    return FModuleManager::LoadModuleChecked<IMeshUtilities>("MeshUtilities")
        .ConvertMeshesToStaticMesh(Components, RootTransform, PackageName);
}

#include "PhysicsEngine/BodySetup.h"

bool UMapBuilderAssetLibrary::CopySimpleCollision(UStaticMesh* Source, UStaticMesh* Destination)
{
    if (!Source || !Destination || Source == Destination || !Source->BodySetup)
    {
        return false;
    }
    Destination->Modify();
    Destination->CreateBodySetup();
    UBodySetup* Body = Destination->BodySetup;
    Body->Modify();
    Body->CopyBodyPropertiesFrom(Source->BodySetup);
    Body->CollisionTraceFlag = Source->BodySetup->CollisionTraceFlag;
    Body->InvalidatePhysicsData();
    Body->CreatePhysicsMeshes();
    Destination->PostEditChange();
    Destination->MarkPackageDirty();
    return true;
}

// Bind component overlap events to native handlers in the Blueprint event graph.
bool UMapBuilderAssetLibrary::ConfigureBlueprintOverlapCallbacks(UObject* BlueprintAsset, FName TriggerComponent, FName ReceiverGetter, FName BeginFunction, FName EndFunction)
{
    UBlueprint* Blueprint = Cast<UBlueprint>(BlueprintAsset);
    if (!Blueprint || !Blueprint->GeneratedClass || Blueprint->UbergraphPages.Num() == 0)
    {
        return false;
    }
    FObjectProperty* Trigger = FindFProperty<FObjectProperty>(Blueprint->GeneratedClass, TriggerComponent);
    UFunction* GetterFunction = Blueprint->GeneratedClass->FindFunctionByName(ReceiverGetter);
    FObjectProperty* Receiver = GetterFunction ? CastField<FObjectProperty>(GetterFunction->GetReturnProperty()) : nullptr;
    if (!Trigger || !Receiver || !GetterFunction->HasAnyFunctionFlags(FUNC_BlueprintPure))
    {
        return false;
    }
    UEdGraph* Graph = Blueprint->UbergraphPages[0];
    const UEdGraphSchema_K2* Schema = GetDefault<UEdGraphSchema_K2>();
    Blueprint->Modify();
    Graph->Modify();
    const FName Events[] = { TEXT("OnComponentBeginOverlap"), TEXT("OnComponentEndOverlap") };
    const FName Functions[] = { BeginFunction, EndFunction };
    for (int32 Index = 0; Index < 2; ++Index)
    {
        FMulticastDelegateProperty* EventProperty = FindFProperty<FMulticastDelegateProperty>(Trigger->PropertyClass, Events[Index]);
        UFunction* Function = Receiver->PropertyClass->FindFunctionByName(Functions[Index]);
        if (!EventProperty || !Function)
        {
            return false;
        }
        UK2Node_ComponentBoundEvent* Event = nullptr;
        for (UEdGraphNode* Node : Graph->Nodes)
        {
            UK2Node_ComponentBoundEvent* Candidate = Cast<UK2Node_ComponentBoundEvent>(Node);
            if (Candidate && Candidate->ComponentPropertyName == TriggerComponent && Candidate->DelegatePropertyName == Events[Index])
            {
                Event = Candidate;
                break;
            }
        }
        if (!Event)
        {
            FGraphNodeCreator<UK2Node_ComponentBoundEvent> Creator(*Graph);
            Event = Creator.CreateNode();
            Event->InitializeComponentBoundEventParams(Trigger, EventProperty);
            Creator.Finalize();
        }
        FGraphNodeCreator<UK2Node_CallFunction> GetterCreator(*Graph);
        UK2Node_CallFunction* Getter = GetterCreator.CreateNode();
        Getter->SetFromFunction(GetterFunction);
        GetterCreator.Finalize();
        FGraphNodeCreator<UK2Node_CallFunction> CallCreator(*Graph);
        UK2Node_CallFunction* Call = CallCreator.CreateNode();
        Call->SetFromFunction(Function);
        CallCreator.Finalize();
        Getter->NodePosX = Event->NodePosX + 300;
        Getter->NodePosY = Event->NodePosY + 250;
        Call->NodePosX = Event->NodePosX + 600;
        Call->NodePosY = Event->NodePosY;
        UEdGraphPin* Then = Event->FindPin(UEdGraphSchema_K2::PN_Then);
        Then->BreakAllPinLinks();
        if (!Schema->TryCreateConnection(Then, Call->FindPin(UEdGraphSchema_K2::PN_Execute)) ||
            !Schema->TryCreateConnection(Getter->FindPin(UEdGraphSchema_K2::PN_ReturnValue), Call->FindPin(UEdGraphSchema_K2::PN_Self)))
        {
            return false;
        }
        for (UEdGraphPin* Pin : Call->Pins)
        {
            if (Pin->Direction != EGPD_Input || Pin->PinName == UEdGraphSchema_K2::PN_Execute || Pin->PinName == UEdGraphSchema_K2::PN_Self)
            {
                continue;
            }
            const FName EventPinName = Pin->PinName == TEXT("OverlappedComp") ? FName(TEXT("OverlappedComponent")) : Pin->PinName;
            UEdGraphPin* EventPin = Event->FindPin(EventPinName);
            if (!EventPin || !Schema->TryCreateConnection(EventPin, Pin))
            {
                return false;
            }
        }
    }
    FBlueprintEditorUtils::MarkBlueprintAsStructurallyModified(Blueprint);
    FKismetEditorUtilities::CompileBlueprint(Blueprint);
    Blueprint->MarkPackageDirty();
    return Blueprint->Status != BS_Error;
}
