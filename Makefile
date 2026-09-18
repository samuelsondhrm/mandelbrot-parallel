OPENCV_PKG ?= opencv5

CXX ?= g++
CXXFLAGS ?= -std=c++17 -Wall -Wextra -Wpedantic
CPPFLAGS += $(shell pkg-config --cflags $(OPENCV_PKG))
LDLIBS += $(shell pkg-config --libs $(OPENCV_PKG))

SERIAL := serial/serial
SERIAL_SOURCE := serial/serial.cpp

.PHONY: help build format format-check clean

help:
	@printf '%s\n' \
	  'make build        Build the serial renderer.' \
	  'make format       Format C++ source files in place.' \
	  'make format-check Check C++ formatting without modifying files.' \
	  'make clean        Remove generated serial artifacts.'

build: $(SERIAL)

$(SERIAL): $(SERIAL_SOURCE)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDLIBS) -o $@

format:
	clang-format -i --style=file $(SERIAL_SOURCE)

format-check:
	clang-format --dry-run --Werror --style=file $(SERIAL_SOURCE)

clean:
	rm -f $(SERIAL) serial/*.jpg serial/*.txt
