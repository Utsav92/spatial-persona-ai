#!/usr/bin/env python3
"""Generate SpatialPersona.xcodeproj (no third-party tooling). Run from visionos/."""
import hashlib, os, sys
H = lambda s: hashlib.md5(s.encode()).hexdigest()[:24].upper()
name = "SpatialPersona"; bundle = "ai.spatialpersona.app"
srcs = sorted(f for f in os.listdir(name) if f.endswith(".swift"))
srcs2 = sorted(f for f in os.listdir("SplatRenderer") if f.endswith(".swift"))
fr2 = {f: H("fr2" + f) for f in srcs2}; bf2 = {f: H("bf2" + f) for f in srcs2}; grp2 = H("grp2")
fr = {f: H("fr" + f) for f in srcs}; bf = {f: H("bf" + f) for f in srcs}
plist, assets = H("plist"), H("assets"); assets_bf = H("assets_bf")
prod, tgt, proj, grp, srcgrp, prodgrp = H("prod"), H("tgt"), H("proj"), H("grp"), H("srcgrp"), H("prodgrp")
sp, rp, fp = H("sp"), H("rp"), H("fp"); cfg_p, cfg_t = H("cfgp"), H("cfgt")
d_p, r_p, d_t, r_t = H("dp"), H("rp2"), H("dt"), H("rt")
L = []
L.append("// !$*UTF8*$!\n{\n\tarchiveVersion = 1;\n\tclasses = {\n\t};\n\tobjectVersion = 56;\n\tobjects = {\n")
L.append("/* Begin PBXBuildFile section */")
for f in srcs: L.append(f'\t\t{bf[f]} = {{isa = PBXBuildFile; fileRef = {fr[f]}; }};')
for f in srcs2: L.append(f'\t\t{bf2[f]} = {{isa = PBXBuildFile; fileRef = {fr2[f]}; }};')
L.append(f'\t\t{assets_bf} = {{isa = PBXBuildFile; fileRef = {assets}; }};')
L.append("/* End PBXBuildFile section */\n\n/* Begin PBXFileReference section */")
for f in srcs: L.append(f'\t\t{fr[f]} = {{isa = PBXFileReference; lastKnownFileType = sourcecode.swift; path = {f}; sourceTree = "<group>"; }};')
for f in srcs2: L.append(f'\t\t{fr2[f]} = {{isa = PBXFileReference; lastKnownFileType = sourcecode.swift; path = {f}; sourceTree = "<group>"; }};')
L.append(f'\t\t{plist} = {{isa = PBXFileReference; lastKnownFileType = text.plist.xml; path = Info.plist; sourceTree = "<group>"; }};')
L.append(f'\t\t{assets} = {{isa = PBXFileReference; lastKnownFileType = folder; path = SampleAssets; sourceTree = "<group>"; }};')
L.append(f'\t\t{prod} = {{isa = PBXFileReference; explicitFileType = wrapper.application; includeInIndex = 0; path = {name}.app; sourceTree = BUILT_PRODUCTS_DIR; }};')
L.append("/* End PBXFileReference section */\n\n/* Begin PBXFrameworksBuildPhase section */")
L.append(f'\t\t{fp} = {{isa = PBXFrameworksBuildPhase; buildActionMask = 2147483647; files = (); runOnlyForDeploymentPostprocessing = 0; }};')
L.append("/* End PBXFrameworksBuildPhase section */\n\n/* Begin PBXGroup section */")
kids = ",".join(f"{fr[f]}" for f in srcs) + f",{plist},{assets}"
L.append(f'\t\t{grp} = {{isa = PBXGroup; children = ({srcgrp}, {grp2}, {prodgrp}); sourceTree = "<group>"; }};')
L.append(f'\t\t{srcgrp} = {{isa = PBXGroup; children = ({kids}); path = {name}; sourceTree = "<group>"; }};')
L.append(f'\t\t{grp2} = {{isa = PBXGroup; children = ({",".join(fr2[f] for f in srcs2)}); path = SplatRenderer; sourceTree = "<group>"; }};')
L.append(f'\t\t{prodgrp} = {{isa = PBXGroup; children = ({prod}); name = Products; sourceTree = "<group>"; }};')
L.append("/* End PBXGroup section */\n\n/* Begin PBXNativeTarget section */")
L.append(f'\t\t{tgt} = {{isa = PBXNativeTarget; buildConfigurationList = {cfg_t}; buildPhases = ({sp}, {fp}, {rp}); buildRules = (); dependencies = (); name = {name}; productName = {name}; productReference = {prod}; productType = "com.apple.product-type.application"; }};')
L.append("/* End PBXNativeTarget section */\n\n/* Begin PBXProject section */")
L.append(f'\t\t{proj} = {{isa = PBXProject; attributes = {{BuildIndependentTargetsInParallel = 1; LastSwiftUpdateCheck = 1600; LastUpgradeCheck = 1600;}}; buildConfigurationList = {cfg_p}; compatibilityVersion = "Xcode 14.0"; developmentRegion = en; hasScannedForEncodings = 0; knownRegions = (en, Base); mainGroup = {grp}; productRefGroup = {prodgrp}; projectDirPath = ""; projectRoot = ""; targets = ({tgt}); }};')
L.append("/* End PBXProject section */\n\n/* Begin PBXResourcesBuildPhase section */")
L.append(f'\t\t{rp} = {{isa = PBXResourcesBuildPhase; buildActionMask = 2147483647; files = ({assets_bf}); runOnlyForDeploymentPostprocessing = 0; }};')
L.append("/* End PBXResourcesBuildPhase section */\n\n/* Begin PBXSourcesBuildPhase section */")
L.append(f'\t\t{sp} = {{isa = PBXSourcesBuildPhase; buildActionMask = 2147483647; files = ({",".join(list(bf[f] for f in srcs) + list(bf2[f] for f in srcs2))}); runOnlyForDeploymentPostprocessing = 0; }};')
L.append("/* End PBXSourcesBuildPhase section */\n\n/* Begin XCBuildConfiguration section */")
common = 'ALWAYS_SEARCH_USER_PATHS = NO; CLANG_ENABLE_MODULES = YES; SDKROOT = xros; SUPPORTED_PLATFORMS = "xros xrsimulator"; XROS_DEPLOYMENT_TARGET = 26.0; SWIFT_VERSION = 5.0; TARGETED_DEVICE_FAMILY = 7;'
for cid, nm, extra in ((d_p, "Debug", 'SWIFT_OPTIMIZATION_LEVEL = "-Onone"; ONLY_ACTIVE_ARCH = YES; GCC_OPTIMIZATION_LEVEL = 0;'), (r_p, "Release", 'SWIFT_OPTIMIZATION_LEVEL = "-O"; SWIFT_COMPILATION_MODE = wholemodule;')):
    L.append(f'\t\t{cid} = {{isa = XCBuildConfiguration; buildSettings = {{{common} {extra}}}; name = {nm}; }};')
tset = (f'PRODUCT_BUNDLE_IDENTIFIER = {bundle}; PRODUCT_NAME = "$(TARGET_NAME)"; INFOPLIST_FILE = {name}/Info.plist; GENERATE_INFOPLIST_FILE = YES; '
        'INFOPLIST_KEY_CFBundleDisplayName = "Spatial Persona"; INFOPLIST_KEY_UILaunchScreen_Generation = YES; MARKETING_VERSION = 0.1.0; CURRENT_PROJECT_VERSION = 1; '
        'CODE_SIGN_STYLE = Automatic; CODE_SIGN_ENTITLEMENTS = SpatialPersona/SpatialPersona.entitlements; CODE_SIGN_IDENTITY = "-"; CODE_SIGNING_ALLOWED = NO; SWIFT_EMIT_LOC_STRINGS = YES; ENABLE_PREVIEWS = YES;')
for cid, nm in ((d_t, "Debug"), (r_t, "Release")):
    L.append(f'\t\t{cid} = {{isa = XCBuildConfiguration; buildSettings = {{{tset}}}; name = {nm}; }};')
L.append("/* End XCBuildConfiguration section */\n\n/* Begin XCConfigurationList section */")
L.append(f'\t\t{cfg_p} = {{isa = XCConfigurationList; buildConfigurations = ({d_p}, {r_p}); defaultConfigurationIsVisible = 0; defaultConfigurationName = Release; }};')
L.append(f'\t\t{cfg_t} = {{isa = XCConfigurationList; buildConfigurations = ({d_t}, {r_t}); defaultConfigurationIsVisible = 0; defaultConfigurationName = Release; }};')
L.append(f"/* End XCConfigurationList section */\n\t}};\n\trootObject = {proj};\n}}\n")
os.makedirs(f"{name}.xcodeproj", exist_ok=True)
open(f"{name}.xcodeproj/project.pbxproj", "w").write("\n".join(L))
print("wrote", f"{name}.xcodeproj", len(srcs), "swift files")
