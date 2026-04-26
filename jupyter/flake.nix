{
  description = "Jupyter notebook environment for construction cost prediction";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { nixpkgs, flake-utils, ... }:
    flake-utils.lib.eachSystem [
      "x86_64-linux"
      "aarch64-linux"
      "x86_64-darwin"
      "aarch64-darwin"
    ] (
      system:
      let
        pkgs = import nixpkgs {
          inherit system;
        };
        lib = pkgs.lib;
        python = pkgs.python312;
        nativeLibs = with pkgs; [
          expat
          gdal
          proj
          geos
          libspatialite
          libtiff
          sqlite
          stdenv.cc.cc.lib
          zlib
        ];
      in
      {
        devShells.default = pkgs.mkShell {
          packages = [
            python
            pkgs.uv
            pkgs.git
            pkgs.pkg-config
          ] ++ lib.optionals pkgs.stdenv.isLinux [
            pkgs.patchelf
          ] ++ lib.optionals pkgs.stdenv.isDarwin [
            pkgs.libiconv
          ];
          buildInputs = nativeLibs;

          UV_PROJECT_ENVIRONMENT = ".venv";
          UV_PYTHON_DOWNLOADS = "never";
          PYTHONNOUSERSITE = "1";
          GDAL_CONFIG = "${pkgs.gdal}/bin/gdal-config";
          GEOS_CONFIG = "${pkgs.geos}/bin/geos-config";
          GDAL_DATA = "${pkgs.gdal}/share/gdal";
          PROJ_DATA = "${pkgs.proj}/share/proj";
          PROJ_LIB = "${pkgs.proj}/share/proj";

          shellHook =
            let
              libPath = lib.makeLibraryPath nativeLibs;
            in
            ''
              export LD_LIBRARY_PATH="${libPath}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              ${lib.optionalString pkgs.stdenv.isDarwin ''
                export DYLD_LIBRARY_PATH="${libPath}''${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
              ''}
              if [ -f .venv/bin/activate ]; then
                . .venv/bin/activate
              fi
              export PATH="${pkgs.uv}/bin:''${PATH}"
              echo "Python: $(python --version)"
              echo "Run 'uv sync' to install dependencies."
              echo "Headless execution: uv run jupyter nbconvert --to notebook --execute Construction_cost_prediction.ipynb --output Construction_cost_prediction_out.ipynb"
            '';
        };

        formatter = pkgs.nixfmt;
      }
    );
}
