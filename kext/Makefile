SDK := $(shell xcrun --sdk macosx --show-sdk-path)
KEXT := build/AqcDirectRing.kext
BIN := $(KEXT)/Contents/MacOS/AqcDirectRing

KCXXFLAGS := -arch arm64e -mkernel -O2 -Wall -Wextra -Wno-deprecated-declarations -Wno-inconsistent-missing-override -fno-exceptions -fno-rtti \
	-fno-common -fapple-kext -DAPPLE -DKERNEL -DNeXT \
	-isysroot $(SDK) \
	-I$(SDK)/System/Library/Frameworks/Kernel.framework/Headers \
	-I.

KLDFLAGS := -arch arm64e -mkernel -Xlinker -kext -nostdlib -isysroot $(SDK) -lkmodc++ -lkmod

all: $(BIN) build/aqc_itr_tool

$(BIN): AqcDirectRing.cpp AqcDirectRing_info.c Info.plist AqcUCIO.h
	mkdir -p $(KEXT)/Contents/MacOS
	cp Info.plist $(KEXT)/Contents/Info.plist
	xcrun clang++ $(KCXXFLAGS) -c AqcDirectRing.cpp -o build/AqcDirectRing.o
	xcrun clang -arch arm64e -mkernel -O2 -DAPPLE -DKERNEL -isysroot $(SDK) \
		-I$(SDK)/System/Library/Frameworks/Kernel.framework/Headers \
		-c AqcDirectRing_info.c -o build/AqcDirectRing_info.o
	xcrun clang++ $(KLDFLAGS) build/AqcDirectRing.o build/AqcDirectRing_info.o -o $(BIN)
	codesign --force -s "-" $(KEXT)

build/aqc_itr_tool: aqc_itr_tool.c AqcUCIO.h
	mkdir -p build
	xcrun cc -O2 -Wall -Wextra -arch arm64 -isysroot $(SDK) -I. \
		-framework IOKit -framework CoreFoundation aqc_itr_tool.c -o build/aqc_itr_tool

clean:
	rm -rf build
