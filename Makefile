CARGO ?= cargo
PREFIX ?= $(HOME)/.local

.PHONY: fmt check-clippy test build release install uninstall verify

fmt:
	$(CARGO) fmt --check

check-clippy:
	$(CARGO) clippy --offline --all-targets --all-features -- -D warnings

test:
	$(CARGO) test --offline

build:
	$(CARGO) build --offline

release:
	$(CARGO) build --release

verify: fmt check-clippy test build

install:
	./packaging/install.sh

uninstall:
	./packaging/uninstall.sh
