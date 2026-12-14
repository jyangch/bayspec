Chat assistants (MCP)
=====================

*BaySpec* ships a `Model Context Protocol <https://modelcontextprotocol.io/>`_
server, ``bayspec-mcp``, so you can fit spectra by talking to a chat assistant
such as Claude Desktop, Claude Code, Cursor or Antigravity, without writing
code. The assistant drives the same fitting engine as the Python API: it
reads your files, builds the model, runs maximum-likelihood fits and Bayesian
sampling, and draws the plots.

Scientific choices stay with you. Before it acts, the assistant asks you for
the energy ranges, the fit statistic, the model, any non-default priors and
each sampling plan, and it passes every warning from *BaySpec* on to you.
Every session can be exported as a standalone Python script that reproduces
the fit.


Install
-------

.. code:: bash

   pip install "bayspec[mcp]"

This installs the MCP SDK, the pure-pip samplers (``nautilus``, ``UltraNest``,
``dynesty``) and the ``bayspec-mcp`` command. ``MultiNest`` is optional; see
:doc:`installation`.

Chat apps start the server themselves and often do not see your shell's
``PATH``, so give them the absolute path of the command:

.. code:: bash

   which bayspec-mcp
   # e.g. /Users/me/.venvs/bayspec/bin/bayspec-mcp

``bayspec-mcp --version`` prints the bayspec version, but it also works
without the ``mcp`` extra. To check that the extra is installed, ask the same
environment for the MCP SDK; it should print a 1.x version:

.. code:: bash

   /Users/me/.venvs/bayspec/bin/python -c "from importlib.metadata import version; print(version('mcp'))"

.. note::

   Once a release with the ``mcp`` extra is on PyPI, ``uv`` users can skip the
   install and let ``uvx`` run the server. In the configuration, ``command`` is
   the absolute path of ``uvx`` (from ``which uvx``, often ``~/.local/bin/uvx``)
   and the rest goes into ``args``:

   .. code:: json

      {
        "mcpServers": {
          "bayspec": {
            "command": "/Users/me/.local/bin/uvx",
            "args": ["--from", "bayspec[mcp]", "bayspec-mcp"]
          }
        }
      }


Configure your chat app
-----------------------

In the examples below, replace ``/abs/path/to/bayspec-mcp`` with the output
of ``which bayspec-mcp``.

**Claude Desktop.** Open *Settings > Developer > Edit Config*, which opens
``~/Library/Application Support/Claude/claude_desktop_config.json`` on macOS,
and add:

.. code:: json

   {
     "mcpServers": {
       "bayspec": {
         "command": "/abs/path/to/bayspec-mcp"
       }
     }
   }

Quit Claude Desktop completely and open it again; it loads servers only at
startup. Do the same after every upgrade of *BaySpec*.

**Claude Code.** Add the server for all your projects:

.. code:: bash

   claude mcp add --transport stdio --scope user bayspec -- /abs/path/to/bayspec-mcp

**Cursor.** Add the same ``mcpServers`` block as for Claude Desktop to
``~/.cursor/mcp.json`` (all projects) or ``.cursor/mcp.json`` (one project).

**Antigravity.** Add the same ``mcpServers`` block to
``~/.gemini/config/mcp_config.json``.


Server options
--------------

Options go after the command, or into an ``"args"`` list in the JSON
configuration (for example ``"args": ["--root-dir", "/"]``).

``--root-dir DIR``
   Every data file, session folder and export must lie inside this folder.
   The default is your home folder. Data on an external disk
   (``/Volumes/...``) needs ``--root-dir /`` or the disk's path.

``--workdir DIR``
   Open this session folder at startup.

``--log-level LEVEL``
   ``DEBUG``, ``INFO``, ``WARNING`` (default) or ``ERROR``. The server log goes
   to the chat app's log files, never into the conversation.


A first conversation
--------------------

A typical single-detector fit looks like this:

1. *"My GECAM ME spectrum is in /Users/me/grb/ME. Fit a cutoff power law with
   pgstat between 8 and 900 keV, and keep the results in /Users/me/grb/fit."*
2. The assistant opens the session folder, lists the files it found
   (source, background, response, exposure, energy range) and asks you to
   confirm the pairing, the energy range and the statistic.
3. It builds the data and the model, shows you the parameters and their
   default priors, and runs a maximum-likelihood fit with a plot of the
   counts spectrum and the residuals.
4. For a Bayesian fit it first shows a sampling plan (sampler, settings,
   seed, result folder) and starts only after you say yes. Each new plan
   needs its own yes.
5. Ask *"export the script"* to get ``exports/fit_script.py`` in the session
   folder. It runs on its own and reproduces the fit. Run it with the Python
   of the environment where bayspec is installed, which sits next to
   ``bayspec-mcp`` (for example
   ``/Users/me/.venvs/bayspec/bin/python fit_script.py``); a plain ``python``
   from another environment cannot import bayspec.


Long runs
---------

Sampling runs as a separate process. It keeps running if you close the chat
app, and the results stay in the session folder. Later, in a new
conversation, open the same session folder and ask *"list my jobs"*; the
assistant finds the run, reports its progress, and summarises the posterior
once it has finished.


The *BaySpec* skill
-------------------

The server sends its working rules to every chat app when it starts. Apps
that read skills can also load the full *BaySpec* skill (data preparation,
model choice, samplers, result checks, scripting). Copy it out with:

.. code:: bash

   bayspec-mcp export-skill DIR

This creates ``DIR/bayspec`` with ``SKILL.md`` and ``references/``; add
``--force`` to replace an earlier copy. Where to put it:

- Claude Code: ``~/.claude/skills`` (all projects) or ``.claude/skills`` in a
  project.
- Cursor: ``~/.cursor/skills`` or ``.cursor/skills`` in a project.
- Antigravity: ``~/.gemini/config/skills`` or ``.agents/skills`` in a project.
- Claude Desktop and claude.ai: zip the folder
  (``cd DIR && zip -r bayspec.zip bayspec``) and upload it under
  *Customize > Skills*.


Troubleshooting
---------------

The app does not list the *BaySpec* tools
   Use the absolute path of ``bayspec-mcp`` in the configuration, then
   restart the app. Claude Desktop writes the server's messages to
   ``~/Library/Logs/Claude/mcp-server-bayspec.log``.

``bayspec-mcp needs the MCP SDK``
   *BaySpec* was installed without the extra; run
   ``pip install "bayspec[mcp]"`` in the same environment.

The assistant still behaves like an older version
   Chat apps keep the server running until they quit. Quit the app
   completely and reopen it after upgrading.

A path is refused as outside the allowed root
   Start the server with a wider ``--root-dir`` (see `Server options`_).

``MultiNest`` is not offered
   It needs the compiled MultiNest library; the other samplers work without
   it.
